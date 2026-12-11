# PitchPal
# PitchPal — Real-Time Facial Expression Recognition & Furhat Coaching Integration

PitchPal is an interactive public-speaking coaching application built around a Furhat social robot (Course **1MD032: Intelligent Interactive Systems**, Uppsala University). This repository contains the real-time **visual facial expression perception module** (`perception/`) designed to run locally on CPU and stream temporally smoothed, safety-gated emotion cues to the Furhat dialogue bridge.

---

## Architecture & Pipeline Overview

The perception module classifies **5 target emotions** (`happy`, `neutral`, `fear`, `sad`, `angry`) from live webcam frames on CPU:

1. **Face Detection & Safety Gating (`OpenCV FaceDetectorYN` / YuNet):** Detects faces at ~3.5–4 FPS and marks frames as `valid: false` (`label_filtered: "unavailable"`) when `no_face`, `multiple_faces`, `low_confidence`, or stale predictions (`prediction_age_ms > 1500 ms`) occur.
2. **Frozen Visual Backbone (`DINOv2 ViT-S/14`):** Extracts normalized representations from $224 \times 224$ RGB face crops without fine-tuning the backbone, comparing two heads:
   * **`CLS` (384-d):** Global whole-face class token.
   * **`Patch2x2` (1,536-d):** Spatial $2 \times 2$ quadrant pooling over the $16 \times 16$ patch grid (separating upper-face brow/eye cues from lower-face mouth/jaw cues).
3. **Lightweight Classifier & Temporal Smoothing:** Uses a standardized **RBF-SVM** / **Logistic Regression** head followed by an **Exponential Moving Average (EMA)** probability filter (`alpha = 0.20`) to suppress single-frame prediction jitter before writing atomic state updates for Furhat.

---

## Repository Structure

```text
PitchPal/
├── perception/
│   ├── src/
│   │   ├── 01_check_data.py         # Verifies PyTorch, OpenCV, webcam, and dataset folders
│   │   ├── 02_make_splits.py        # Builds deterministic, leak-free train/val/test splits
│   │   ├── 03_extract_features.py   # Extracts & caches frozen DINOv2 CLS and Patch2x2 features
│   │   ├── 04_train_and_eval.py     # Tunes heads on val split and evaluates held-out test Macro F1
│   │   └── 05_webcam_and_eval.py    # Runs live YuNet + DINOv2 + EMA webcam loop & IPC JSON output
│   ├── results/
│   │   ├── benchmark_summary.csv            # Held-out test metrics (DiffusionFER & FER2013)
│   │   ├── cross_dataset_summary.csv        # Cross-domain & combined generalization results
│   │   ├── classification_reports.txt       # Per-class precision, recall, and F1 scores
│   │   ├── cm_*.png                         # Confusion matrices for CLS vs. Patch2x2 heads
│   │   ├── webcam_benchmark_*.json          # Live CPU latency & temporal stability benchmarks
│   │   ├── webcam_log_*.csv                 # Frame-by-frame live evaluation logs
│   │   └── latest_expression.json           # Live atomic IPC state file read by Furhat bridge
│   ├── data/        # (gitignored) Raw DiffusionFER and FER2013 datasets
│   ├── features/    # (gitignored) Cached .npz DINOv2 feature matrices
│   └── models/      # (gitignored) Trained .joblib classifier pipelines & YuNet ONNX weights
├── .gitignore
└── README.md
