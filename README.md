# PitchPal — Real-Time Facial Expression Recognition & Furhat Coaching Integration

PitchPal is an interactive public-speaking coaching application built around a Furhat social robot (Course **1MD032: Intelligent Interactive Systems**, Uppsala University). This repository contains the real-time **visual facial expression perception module** (`perception/`) designed to run locally on CPU and stream temporally smoothed, safety-gated emotion cues to the Furhat dialogue bridge.

---

## Architecture & Pipeline Overview

The perception module classifies **5 target emotions** (`happy`, `neutral`, `fear`, `sad`, `angry`) from live webcam frames on CPU:

1. **Face Detection & Safety Gating (`OpenCV FaceDetectorYN` / YuNet):** Detects faces at ~3.5–4 FPS and marks frames as `valid: false` (`label_filtered: "unavailable"`) when `no_face`, `multiple_faces`, `low_confidence`, or stale predictions (`prediction_age_ms > 1500 ms`) occur.
2. **Frozen Visual Backbone (`DINOv2 ViT-S/14`):** Extracts normalized representations from 224x224 RGB face crops without fine-tuning the backbone, comparing two heads:
   * **`CLS` (384-d):** Global whole-face class token.
   * **`Patch2x2` (1,536-d):** Spatial 2x2 quadrant pooling over the 16x16 patch grid (separating upper-face brow/eye cues from lower-face mouth/jaw cues).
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
```

---

## Verified Benchmark Results

### 1. Offline Classification & Cross-Dataset Generalization (Metric 1)

All classifiers were selected strictly on the validation split and evaluated unfiltered on held-out test splits:

| Training Set | Test Set | Head | Dims | Best Classifier | Test Macro F1 | Test Accuracy |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **DiffusionFER** | DiffusionFER | `CLS` | 384 | `LogReg_C0.1` | **0.8218** | 88.24% |
| **DiffusionFER** | DiffusionFER | `Patch2x2` | 1536 | `LogReg_C10.0` | **0.7669** | 83.66% |
| **FER2013** | FER2013 | `CLS` | 384 | `RBF_SVM_C3.0` | **0.5480** | 54.93% |
| **FER2013** | FER2013 | `Patch2x2` | 1536 | `RBF_SVM_C3.0` | **0.5864** | 58.93% |
| **DiffusionFER** *(cross)* | FER2013 | `CLS` | 384 | `LogReg_C0.1` | 0.3162 | — |
| **DiffusionFER** *(cross)* | FER2013 | `Patch2x2` | 1536 | `LogReg_C10.0` | 0.3704 | — |
| **FER2013** *(cross)* | DiffusionFER | `CLS` | 384 | `RBF_SVM_C3.0` | 0.4048 | — |
| **FER2013** *(cross)* | DiffusionFER | `Patch2x2` | 1536 | `RBF_SVM_C3.0` | 0.4324 | — |
| **Combined** *(DiffFER + FER2013)* | DiffusionFER | `CLS` | 384 | `RBF_SVM_C1.0` | **0.7620** | — |
| **Combined** *(DiffFER + FER2013)* | FER2013 | `CLS` | 384 | `RBF_SVM_C1.0` | **0.5494** | — |
| **Combined** *(DiffFER + FER2013)* | DiffusionFER | `Patch2x2` | 1536 | `RBF_SVM_C1.0` | **0.6726** | — |
| **Combined** *(DiffFER + FER2013)* | FER2013 | `Patch2x2` | 1536 | `RBF_SVM_C1.0` | **0.5708** | — |

Key findings:
* Both heads exceed the `0.70` unfiltered Macro F1 target on `DiffusionFER`.
* Models trained solely on synthetic `DiffusionFER` faces generalize poorly to real human `FER2013` faces (`0.316–0.370`), whereas combining both datasets lifts real-face performance to `0.571` (`Patch2x2`) while preserving strong performance on `DiffusionFER`.
* Spatial `Patch2x2` pooling outperforms global `CLS` pooling across every evaluation involving real human faces.

### 2. Live CPU Latency & Temporal Stability (Metric 2)

Measured live on laptop CPU (`--target-fps 4.0 --ema-alpha 0.20 --conf-thresh 0.35`):

| Model | Effective FPS | Median Latency | p95 Latency | Valid Coverage | Label Switches (Raw -> Filtered) | Switch Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Combined_Patch2x2`** | 3.49 FPS | **87.8 ms** | **119.7 ms** | 100.0% | 6 -> 0 | **100.0%** |
| **`Combined_CLS`** | 3.69 FPS | **97.5 ms** | **197.9 ms** | 60.9% | 26 -> 2 | **92.3%** |

Both models run well within the `<= 500 ms` end-to-end latency budget and exceed the `>= 50%` label-switch reduction target.

---

## Furhat Integration Contract (`latest_expression.json`)

During live execution, `05_webcam_and_eval.py` atomically updates `perception/results/latest_expression.json` on every processed frame. The Furhat dialogue skill should poll this file and **only adapt coaching behavior when `valid == true` and `stale == false`**:

```json
{
  "timestamp_utc": "2026-12-11T20:40:12.345678+00:00",
  "model": "Combined_Patch2x2",
  "feature_type": "Patch2x2",
  "valid": true,
  "stale": false,
  "status": "ok",
  "label_filtered": "neutral",
  "confidence_filtered": 0.6142,
  "label_raw": "neutral",
  "confidence_raw": 0.6410,
  "latency_ms": 87.8,
  "prediction_age_ms": 0.0
}
```

* **`status` values:** `"ok"`, `"no_face"`, `"multiple_faces"`, `"low_confidence"`.
* **Safe fallback:** Whenever `valid` is `false` or `stale` is `true`, `label_filtered` is set to `"unavailable"` so the Furhat skill ignores visual affect and relies solely on speech/dialogue cues.

---

## Setup & Usage

1. **Create a Python 3.12 virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install opencv-python scikit-learn pandas numpy pillow matplotlib joblib tqdm
   ```
2. **Place datasets (for training/re-evaluation):**
   * Extract `DiffusionEmotion_S` into `perception/data/DiffusionFER/` (with emotion archives unpacked under `cropped/`).
   * Extract `FER2013` (`train/` and `test/` folders) into `perception/data/FER2013/`.
3. **Run the pipeline end-to-end:**
   ```bash
   python perception/src/01_check_data.py
   python perception/src/02_make_splits.py
   python perception/src/03_extract_features.py
   python perception/src/04_train_and_eval.py
   python perception/src/05_webcam_and_eval.py --model perception/models/Combined_Patch2x2.joblib --ema-alpha 0.20
