import os
import argparse
import pydicom
import numpy as np
import pandas as pd
import cv2
from scipy import ndimage


class PediatricChestCTProcessor:
    """
    Automated pipeline for pediatric chest CT quality control, bed-detached
    thoracic body segmentation, reference Dw calculation (AAPM Reports 204 & 220),
    and exact 3D-to-2D spatial projection onto AP scout radiographs.
    """
    def __init__(self, input_root: str, output_root: str):
        self.input_root = input_root
        self.output_root = output_root
        self.npy_dir = os.path.join(self.output_root, "Cropped_AP_Scouts_NPY")
        os.makedirs(self.npy_dir, exist_ok=True)
        self.all_records = []

        # AAPM Report 204 chest conversion constants (32-cm PMMA body phantom reference)
        self.alpha_chest = 3.704369
        self.beta_chest = 0.03671937

    @staticmethod
    def parse_age_to_years(age_str) -> float:
        try:
            s = str(age_str).strip().upper()
            if not s or s in ['UNKNOWN', 'NAN']:
                return np.nan
            if s.endswith('Y'):
                return float(s[:-1])
            elif s.endswith('M'):
                return float(s[:-1]) / 12.0
            elif s.endswith('D'):
                return float(s[:-1]) / 365.0
            return float(s)
        except Exception:
            return np.nan

    @staticmethod
    def scan_patient_folder(patient_dir: str):
        scout_candidates, series_dict, axial_ctdis = [], {}, []
        for root, _, files in os.walk(patient_dir):
            for f in files:
                fpath = os.path.join(root, f)
                try:
                    ds = pydicom.dcmread(fpath, stop_before_pixels=True)
                    if getattr(ds, 'Modality', '') != 'CT' or not hasattr(ds, 'Rows'):
                        continue

                    img_type = [str(x).upper() for x in getattr(ds, 'ImageType', [])]
                    desc = str(getattr(ds, 'SeriesDescription', '')).upper()
                    uid = str(getattr(ds, 'SeriesInstanceUID', 'Unknown'))

                    is_scout = ('LOCALIZER' in img_type or any(k in desc for k in ['SCOUT', 'SURVIEW', 'TOPOGRAM']))
                    if is_scout:
                        scout_candidates.append(fpath)
                    else:
                        series_dict.setdefault(uid, []).append(fpath)
                        if hasattr(ds, 'CTDIvol') and ds.CTDIvol is not None and float(ds.CTDIvol) > 0:
                            axial_ctdis.append(float(ds.CTDIvol))
                except Exception:
                    continue

        best_scout = scout_candidates[0] if scout_candidates else None
        best_axial = max(series_dict.values(), key=len) if series_dict else []
        ctdivol = float(np.max(axial_ctdis)) if axial_ctdis else np.nan
        return best_scout, best_axial, ctdivol

    @staticmethod
    def segment_thoracic_body(hu_image: np.ndarray, pixel_spacing) -> tuple[np.ndarray, float]:
        """
        Thresholds > -300 HU, applies 9x9 elliptical morphological opening to detach
        the examination table, retains largest connected component, and fills internal lung holes.
        """
        binary = (hu_image > -300.0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        if num_labels <= 1:
            return np.zeros_like(hu_image, dtype=bool), 0.0

        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        body_shell = (labels == largest_label)
        body_mask = ndimage.binary_fill_holes(body_shell)

        pixel_area_cm2 = (float(pixel_spacing[0]) * float(pixel_spacing[1])) / 100.0
        area_cm2 = float(np.sum(body_mask) * pixel_area_cm2)
        return body_mask, area_cm2

    @staticmethod
    def project_3d_axial_to_scout(axial_ds, scout_ds) -> int:
        """Projects 3D axial slice coordinates onto the 2D AP scout row index."""
        ipp_sc = np.array([float(x) for x in scout_ds.ImagePositionPatient])
        iop_sc = [float(x) for x in getattr(scout_ds, 'ImageOrientationPatient', [1, 0, 0, 0, 1, 0])]
        row_vec_sc = np.array(iop_sc[:3])
        col_vec_sc = np.array(iop_sc[3:])
        dy_sc = float(scout_ds.PixelSpacing[1])

        ipp_ax = np.array([float(x) for x in axial_ds.ImagePositionPatient])
        diff = ipp_ax - ipp_sc

        if abs(row_vec_sc[2]) > abs(col_vec_sc[2]):
            scout_row = np.dot(diff, row_vec_sc) / dy_sc
        else:
            scout_row = np.dot(diff, col_vec_sc) / dy_sc

        return int(round(scout_row))

    def process_single_patient(self, p_name: str, p_path: str) -> dict:
        scout_path, axial_paths, ctdivol = self.scan_patient_folder(p_path)

        if not scout_path or len(axial_paths) < 10:
            return {"Patient": p_name, "Status": "Excluded: Missing AP scout or <10 axial slices"}

        scout_ds = pydicom.dcmread(scout_path)
        age_str = getattr(scout_ds, 'PatientAge', 'Unknown')
        age_years = self.parse_age_to_years(age_str)
        if not np.isnan(age_years) and age_years >= 18.0:
            return {"Patient": p_name, "Age": age_str, "Status": "Excluded: Age >= 18 years"}

        sex = getattr(scout_ds, 'PatientSex', 'Unknown')
        scout_hu = (
            scout_ds.pixel_array * float(getattr(scout_ds, 'RescaleSlope', 1.0))
            + float(getattr(scout_ds, 'RescaleIntercept', 0.0))
        )

        # Standardize anatomical orientation (cranial-to-caudal)
        iop_sc = [float(x) for x in getattr(scout_ds, 'ImageOrientationPatient', [1, 0, 0, 0, 1, 0])]
        row_vec_sc, col_vec_sc = np.array(iop_sc[:3]), np.array(iop_sc[3:])
        flipped_ud = False
        if abs(row_vec_sc[2]) > abs(col_vec_sc[2]):
            scout_hu = scout_hu.T
            if row_vec_sc[2] > 0:
                scout_hu = np.flipud(scout_hu)
                flipped_ud = True
        else:
            if col_vec_sc[2] > 0:
                scout_hu = np.flipud(scout_hu)
                flipped_ud = True

        axial_datasets = [pydicom.dcmread(f) for f in axial_paths]
        axial_datasets.sort(key=lambda x: float(x.ImagePositionPatient[2]))

        valid_dw, axial_rows_on_scout = [], []
        for ds in axial_datasets:
            hu_img = (
                ds.pixel_array * float(getattr(ds, 'RescaleSlope', 1.0))
                + float(getattr(ds, 'RescaleIntercept', 0.0))
            )
            mask, area_cm2 = self.segment_thoracic_body(hu_img, ds.PixelSpacing)

            # Exclude non-thoracic boundary slices (< 25.0 cm^2)
            if area_cm2 > 25.0:
                mean_hu = float(np.mean(hu_img[mask]))
                val = ((mean_hu / 1000.0) + 1.0) * (area_cm2 / np.pi)
                dw = float(2.0 * np.sqrt(max(0.0, val)))
                valid_dw.append(dw)

                scout_row = self.project_3d_axial_to_scout(ds, scout_ds)
                if flipped_ud:
                    scout_row = scout_hu.shape[0] - 1 - scout_row
                axial_rows_on_scout.append(scout_row)

        if len(valid_dw) < 10:
            return {"Patient": p_name, "Age": age_str, "Status": "Excluded: <10 valid thoracic slices"}

        mean_dw = float(np.mean(valid_dw))
        central_dw = float(valid_dw[len(valid_dw) // 2])
        f_factor = self.alpha_chest * np.exp(-self.beta_chest * mean_dw)
        ssde = float(f_factor * ctdivol) if not np.isnan(ctdivol) else np.nan

        # Crop vertically with ±5 px margin while preserving full lateral FOV
        r_min_clamped = max(0, min(axial_rows_on_scout) - 5)
        r_max_clamped = min(scout_hu.shape[0], max(axial_rows_on_scout) + 5)
        cropped_scout = scout_hu[r_min_clamped:r_max_clamped, :].astype(np.float32)
        np.save(os.path.join(self.npy_dir, f"{p_name}.npy"), cropped_scout)

        return {
            "Patient": p_name,
            "Age": age_str,
            "Gender": sex,
            "CTDIvol (mGy)": round(ctdivol, 4) if not np.isnan(ctdivol) else np.nan,
            "Ground Truth Mean Dw (cm)": round(mean_dw, 4),
            "Ground Truth Central Dw (cm)": round(central_dw, 4),
            "Reference SSDE (mGy)": round(ssde, 4) if not np.isnan(ssde) else np.nan,
            "Status": "Clean",
        }

    def run(self):
        patients = sorted([d for d in os.listdir(self.input_root) if os.path.isdir(os.path.join(self.input_root, d))])
        for idx, p_name in enumerate(patients, 1):
            print(f"[{idx}/{len(patients)}] Processing {p_name}...")
            self.all_records.append(self.process_single_patient(p_name, os.path.join(self.input_root, p_name)))

        df = pd.DataFrame(self.all_records)
        out_excel = os.path.join(self.output_root, "Dataset_Metadata.xlsx")
        df.to_excel(out_excel, index=False)
        print(f"Preprocessing complete. Summary saved to: {out_excel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess pediatric chest CT DICOMs and extract Dw.")
    parser.add_argument("--dicom_dir", type=str, default="./data/raw_dicom", help="Path to root DICOM directory")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Path to save cropped NPYs and metadata")
    args = parser.parse_args()

    processor = PediatricChestCTProcessor(args.dicom_dir, args.output_dir)
    processor.run()
