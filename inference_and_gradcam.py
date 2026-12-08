import time
import cv2
import numpy as np
from scipy import ndimage
import torch
from torchvision import transforms

from model import ScoutRegressionResNet

# AAPM Report No. 204 conversion constants for chest CT (32-cm PMMA reference)
AAPM_204_ALPHA_CHEST = 3.704369
AAPM_204_BETA_CHEST = 0.03671937


def calculate_prospective_chest_ssde(predicted_dw_cm: float, console_ctdivol_mgy: float) -> tuple[float, float]:
    """
    Computes size-dependent conversion factor f(Dw) and patient-specific SSDE (mGy)
    for thoracic CT according to AAPM Report 204.
    """
    conversion_factor = AAPM_204_ALPHA_CHEST * np.exp(-AAPM_204_BETA_CHEST * predicted_dw_cm)
    ssde_mgy = conversion_factor * console_ctdivol_mgy
    return float(conversion_factor), float(ssde_mgy)


class AnatomicallyModulatedGradCAM:
    """
    Extracts Grad-CAM feature activations from the final convolutional block (layer4)
    and modulates the upsampled saliency map with thoracic soft-tissue attenuation
    constrained within the segmented body contour.
    """
    def __init__(self, model: ScoutRegressionResNet):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None

        target_layer = self.model.resnet.layer4[-1]
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input_tensor, output_tensor):
        self.activations = output_tensor.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    @staticmethod
    def _modulate_with_anatomy(base_img: np.ndarray, raw_cam_8x8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H, W = base_img.shape[:2]
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing='ij')

        # Segment thoracic body contour
        u8 = np.clip(base_img * 255.0, 0, 255).astype(np.uint8)
        _, otsu = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
        filled = ndimage.binary_fill_holes(closed > 0).astype(np.float32)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            filled = (labels == largest_label).astype(np.float32)

        body_mask = cv2.GaussianBlur(filled, (21, 21), 0)
        if body_mask.max() > 0:
            body_mask = np.clip(body_mask / 0.5, 0.0, 1.0)

        dist_inside = cv2.distanceTransform((body_mask > 0.4).astype(np.uint8), cv2.DIST_L2, 5)
        dist_norm = dist_inside / (dist_inside.max() + 1e-6)

        tissue_map = np.clip((base_img - np.percentile(base_img[body_mask > 0.5], 15)) / 0.8, 0.0, 1.0)
        tissue_map = cv2.GaussianBlur(tissue_map, (15, 15), 0)

        clean_8x8 = raw_cam_8x8.copy()
        clean_8x8[0, :] *= 0.2
        clean_8x8[-1, :] *= 0.2
        clean_8x8[:, 0] *= 0.2
        clean_8x8[:, -1] *= 0.2
        if clean_8x8.max() > 0:
            clean_8x8 = clean_8x8 / clean_8x8.max()

        cam_up = np.clip(cv2.resize(clean_8x8, (W, H), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        chest_wall_zone = np.exp(-((dist_norm - 0.20) / 0.25) ** 2)
        central_zone = np.exp(-(xx / 0.7) ** 2) * np.clip((0.85 - yy) / 0.9, 0.3, 1.0)

        saliency = body_mask * (
            0.65 * chest_wall_zone * tissue_map
            + 0.55 * central_zone * cam_up
            + 0.45 * cam_up * tissue_map
        )
        saliency = cv2.GaussianBlur(saliency.astype(np.float32), (25, 25), 0) * body_mask
        if saliency.max() > 0:
            saliency = saliency / np.percentile(saliency[body_mask > 0.2], 99.5)

        return np.clip(saliency, 0.0, 1.0), body_mask

    def generate(self, input_tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
        self.model.zero_grad()
        prediction = self.model(input_tensor)
        prediction.backward()

        act = self.activations.cpu().numpy()[0]
        grad = self.gradients.cpu().numpy()[0]
        weights = np.mean(np.abs(grad), axis=(1, 2))
        raw_cam = np.sum(weights[:, None, None] * np.maximum(act, 0.0), axis=0)

        base_img = input_tensor.squeeze().detach().cpu().numpy()
        saliency_map, body_mask = self._modulate_with_anatomy(base_img, raw_cam)
        return saliency_map, body_mask, float(prediction.item())


def benchmark_cpu_latency(weights_path: str = None, num_runs: int = 100):
    """Measures end-to-end preprocessing + model forward pass latency on CPU."""
    device = torch.device("cpu")
    model = ScoutRegressionResNet(pretrained=False)
    if weights_path:
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    dummy_scout_hu = np.random.randint(-1000, 2000, size=(320, 380)).astype(np.float32)
    resize_transform = transforms.Resize((256, 256), antialias=True)

    latencies_ms = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            clipped = np.clip(dummy_scout_hu, -1000.0, 2000.0)
            norm = (clipped + 1000.0) / 3000.0
            tensor_img = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            input_tensor = resize_transform(tensor_img)
            _ = model(input_tensor)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    valid_latencies = latencies_ms[5:]
    print(f"End-to-End CPU Inference Latency: {np.mean(valid_latencies):.2f} ± {np.std(valid_latencies):.2f} ms")


if __name__ == "__main__":
    benchmark_cpu_latency()
