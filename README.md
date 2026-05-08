# LEGO Piece Detection & Counting

**NorQuest College · CMPT 3520 Machine Learning II · Sept–Dec 2025**  
Team: Angela Lekivetz, Aquiles Escarrara Ruiz, Victoriia Biragova

A two-phase computer vision pipeline for detecting and counting LEGO pieces in images : progressing from classical image processing techniques to a fine-tuned deep learning object detector.

---

## Results

| Metric | Score |
|---|---|
| Mean Precision | 0.935 |
| Mean Recall | 0.978 |
| mAP @ 0.5 (IoU) | 0.976 |

---

## Project Overview

### Phase 1 : Classical Computer Vision

Explored and benchmarked three segmentation techniques using OpenCV to count LEGO pieces in photos taken under natural lighting conditions:

- **Thresholding** : global (manual threshold) and adaptive (Gaussian), with Otsu's method for automated threshold selection
- **Edge Detection** : Canny edge detector with Gaussian blur preprocessing
- **Color-Based Segmentation** : RG chromaticity normalization to reduce lighting sensitivity

Each method was evaluated with histogram analysis to justify parameter choices. Three preprocessing approaches were compared : histogram equalization, white balancing, and contrast enhancement : with contrast enhancement producing the cleanest segmentation masks. Contours were detected and filtered on the contrast-enhanced output to produce final piece counts.

### Phase 2 : Deep Learning Object Detection

Fine-tuned a **Faster R-CNN (ResNet-50 FPN backbone)** on the [Biggest LEGO Dataset (600 parts)](https://www.kaggle.com/datasets/dreamfactor/biggest-lego-dataset-600-parts) from Kaggle.

- 500-image subset used for compute efficiency
- 70/30 train/validation split
- Trained for 5 epochs with confidence threshold of 0.5 at inference
- Evaluation metrics: precision, recall, and mAP@0.5 via `torchmetrics`

The model achieved a mAP@0.5 of **0.976**, precision of **0.935**, and recall of **0.978** on the validation set.

---

## Tech Stack

- **Python** : core language
- **OpenCV** : image processing and classical segmentation (Phase 1)
- **PyTorch + torchvision** : model training and inference (Phase 2)
- **torchmetrics** : mAP evaluation
- **scikit-learn** : dataset splitting utilities
- **Matplotlib** : visualization throughout
- **Google Colab** : training environment

---

## Repository Structure

```
lego-piece-detection/
├── lego_piece_detection.ipynb              # Full notebook (Phase 1 + Phase 2)
├── lego_detector.pth                   # Saved model weights
├── Photos/                             # Sample LEGO images (Phase 1)
└── README.md
```

---

## Setup & Usage

### Requirements

```bash
pip install torch torchvision opencv-python matplotlib scikit-learn torchmetrics kagglehub
```

### Running the Notebook

1. Clone the repo and open the notebook in Google Colab or Jupyter.
2. Mount your Google Drive and update `root_path` to your working directory.
3. Download the Phase 1 images from the link in the notebook and place them in a `Photos/` folder.
4. The Phase 2 dataset downloads automatically via `kagglehub`.
5. Run all cells sequentially : Phase 1 and Phase 2 are self-contained sections.

### Inference on New Images

Load the saved model and run `run_inference(image_path, filename)` on any LEGO image. Bounding boxes are drawn for all detections with confidence above 0.5.

---

## Notes

- Phase 2 training used a 500-image subset due to compute constraints. Training on the full dataset would likely improve generalization further.
- The Faster R-CNN backbone was initialized with pretrained ImageNet weights and fine-tuned for single-class LEGO detection.
- Training was run on Google Colab with a T4 GPU.
