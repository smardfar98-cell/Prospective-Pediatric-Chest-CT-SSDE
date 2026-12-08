# Prospective Pediatric Chest CT Dosimetry via Deep Learning Regression

Official PyTorch implementation for the manuscript:
**"Direct Deep Learning Regression of Water-Equivalent Diameter from 2D Localizers for Prospective Pediatric Chest CT Dosimetry"**

## Overview
This repository provides a lightweight, end-to-end deep learning regression framework to estimate volumetric mean water-equivalent diameter ($D_w$) and prospective size-specific dose estimates ($\text{SSDE}$) directly from routine 2D anterior–posterior (AP) localizer radiographs prior to pediatric chest CT acquisition, adhering to **AAPM Report 204** and **AAPM Report 220** formalisms.

## Repository Structure
- `preprocess.py`: DICOM quality control screening, orientation standardization, morphological table removal (`-300 HU` threshold + `9×9` elliptical opening), voxel-level reference $D_w$ extraction, and exact 3D-to-2D spatial projection cropping.
- `dataset.py`: PyTorch dataset loader, Hounsfield unit windowing (`[-1000, 2000]` HU), linear normalization, and spatial data augmentation transforms.
- `model.py`: Modified single-channel ResNet-34 architecture for direct scalar $D_w$ regression.
- `train.py`: Model training pipeline using L1 loss, Adam optimizer (`lr = 1.5e-4`), and Cosine Annealing learning rate scheduling.
- `inference_and_gradcam.py`: AAPM Report 204 prospective thoracic $\text{SSDE}$ calculation, anatomically modulated Grad-CAM interpretability module, and CPU inference latency benchmark.

## Expected Input Directory Format
```text
data/raw_dicom/
├── Patient_001/
│   ├── Series_01_AP_Scout/
│   └── Series_02_Axial_Chest_CT/
└── Patient_002/
    ├── Series_01_AP_Scout/
    └── Series_02_Axial_Chest_CT/
