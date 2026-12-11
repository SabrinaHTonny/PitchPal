from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")  # Saves plots cleanly without popping up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TARGET_CLASSES = ["happy", "neutral", "fear", "sad", "angry"]
RANDOM_SEED = 42


def load_features(npz_path: Path) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    return {
        "CLS": data["X_cls"].astype(np.float32),
        "Patch2x2": data["X_patch2x2"].astype(np.float32),
        "labels": data["labels"].astype(str),
        "splits": data["splits"].astype(str),
    }


def make_candidates():
    """Identical classifier families and hyperparameters tested for both CLS and 2x2 Patch."""
    return [
        ("LogReg_C0.01", lambda prob=False: LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("LogReg_C0.1",  lambda prob=False: LogisticRegression(C=0.1,  max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("LogReg_C1.0",  lambda prob=False: LogisticRegression(C=1.0,  max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("LogReg_C10.0", lambda prob=False: LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("RBF_SVM_C1.0", lambda prob=False: SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=prob, random_state=RANDOM_SEED)),
        ("RBF_SVM_C3.0", lambda prob=False: SVC(kernel="rbf", C=3.0, class_weight="balanced", probability=prob, random_state=RANDOM_SEED)),
        ("MLP_128_a1e-3", lambda prob=False: MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=300, early_stopping=True, random_state=RANDOM_SEED)),
        ("MLP_128_a1e-1", lambda prob=False: MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-1, max_iter=300, early_stopping=True, random_state=RANDOM_SEED)),
    ]


def select_and_train(X_train, y_train, X_val, y_val):
    """Selects the best classifier on the validation split only, then returns a probability-ready model."""
    best_name = None
    best_factory = None
    best_val_f1 = -1.0

    for name, factory in make_candidates():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", factory(prob=False)),
        ])
        pipe.fit(X_train, y_train)
        val_preds = pipe.predict(X_val)
        val_f1 = f1_score(y_val, val_preds, labels=TARGET_CLASSES, average="macro")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name = name
            best_factory = factory

    # Refit the winning classifier with probability=True (needed for webcam confidence scores)
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", best_factory(prob=True)),
    ])
    final_pipe.fit(X_train, y_train)
    return best_name, best_val_f1, final_pipe


def save_confusion_matrix(y_true, y_pred, title: str, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=TARGET_CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=TARGET_CLASSES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    features_dir = Path("perception/features")
    models_dir = Path("perception/models")
    results_dir = Path("perception/results")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    datasets = {}
    for name in ["DiffusionFER", "FER2013"]:
        npz_path = features_dir / f"{name}_dinov2_vits14.npz"
        if npz_path.exists():
            datasets[name] = load_features(npz_path)

    if not datasets:
        print("No feature files found in perception/features/. Run 03_extract_features.py first.")
        return

    summary_rows = []
    trained_models = {}
    report_blocks = []

    print("=== Training & Evaluating CLS vs. 2x2 Patch Heads (Unfiltered) ===\n")
    for ds_name, data in datasets.items():
        splits = data["splits"]
        y = data["labels"]
        tr, va, te = splits == "train", splits == "val", splits == "test"

        for feat_name in ["CLS", "Patch2x2"]:
            X = data[feat_name]
            print(f"Tuning {ds_name} | {feat_name} ({X.shape[1]} dims)...")
            best_name, val_f1, model = select_and_train(X[tr], y[tr], X[va], y[va])

            test_preds = model.predict(X[te])
            test_f1 = f1_score(y[te], test_preds, labels=TARGET_CLASSES, average="macro")
            test_acc = accuracy_score(y[te], test_preds)

            # Save model bundle for live webcam inference later
            model_path = models_dir / f"{ds_name}_{feat_name}.joblib"
            joblib.dump(
                {
                    "pipeline": model,
                    "classes": TARGET_CLASSES,
                    "dataset": ds_name,
                    "feature_type": feat_name,
                    "best_model_name": best_name,
                    "val_macro_f1": round(val_f1, 4),
                    "test_macro_f1": round(test_f1, 4),
                },
                model_path,
            )

            # Save confusion matrix PNG
            cm_path = results_dir / f"cm_{ds_name}_{feat_name}.png"
            save_confusion_matrix(
                y[te],
                test_preds,
                f"{ds_name} — {feat_name} ({best_name})\nTest Macro F1 = {test_f1:.3f}",
                cm_path,
            )

            # Collect per-class report
            cls_rep = classification_report(y[te], test_preds, labels=TARGET_CLASSES, digits=3)
            report_blocks.append(f"=== {ds_name} | {feat_name} | {best_name} ===\n{cls_rep}\n")

            summary_rows.append({
                "Dataset": ds_name,
                "Head": feat_name,
                "Dims": X.shape[1],
                "Best_Classifier": best_name,
                "Val_Macro_F1": round(val_f1, 4),
                "Test_Macro_F1": round(test_f1, 4),
                "Test_Acc": round(test_acc, 4),
            })
            trained_models[(ds_name, feat_name)] = model

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "benchmark_summary.csv", index=False)
    (results_dir / "classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    print("\n=== MAIN BENCHMARK RESULTS (HELD-OUT TEST SPLIT) ===")
    print(summary_df.to_string(index=False))

    # Bonus: Cross-Dataset Generalization + Combined Model (if both datasets are present)
    if "DiffusionFER" in datasets and "FER2013" in datasets:
        print("\n=== CROSS-DATASET & COMBINED GENERALIZATION CHECK ===")
        cross_rows = []
        for feat_name in ["CLS", "Patch2x2"]:
            # 1. DiffusionFER model -> FER2013 test
            fer = datasets["FER2013"]
            fer_te = fer["splits"] == "test"
            preds_d2f = trained_models[("DiffusionFER", feat_name)].predict(fer[feat_name][fer_te])
            cross_rows.append({
                "Train_On": "DiffusionFER",
                "Test_On": "FER2013",
                "Head": feat_name,
                "Test_Macro_F1": round(f1_score(fer["labels"][fer_te], preds_d2f, labels=TARGET_CLASSES, average="macro"), 4),
            })

            # 2. FER2013 model -> DiffusionFER test
            dif = datasets["DiffusionFER"]
            dif_te = dif["splits"] == "test"
            preds_f2d = trained_models[("FER2013", feat_name)].predict(dif[feat_name][dif_te])
            cross_rows.append({
                "Train_On": "FER2013",
                "Test_On": "DiffusionFER",
                "Head": feat_name,
                "Test_Macro_F1": round(f1_score(dif["labels"][dif_te], preds_f2d, labels=TARGET_CLASSES, average="macro"), 4),
            })

            # 3. Combined (DiffusionFER + FER2013) -> tested on each separately
            X_comb_tr = np.concatenate([dif[feat_name][dif["splits"] == "train"], fer[feat_name][fer["splits"] == "train"]], axis=0)
            y_comb_tr = np.concatenate([dif["labels"][dif["splits"] == "train"], fer["labels"][fer["splits"] == "train"]], axis=0)
            X_comb_va = np.concatenate([dif[feat_name][dif["splits"] == "val"], fer[feat_name][fer["splits"] == "val"]], axis=0)
            y_comb_va = np.concatenate([dif["labels"][dif["splits"] == "val"], fer["labels"][fer["splits"] == "val"]], axis=0)

            comb_name, comb_val_f1, comb_model = select_and_train(X_comb_tr, y_comb_tr, X_comb_va, y_comb_va)
            joblib.dump(
                {
                    "pipeline": comb_model,
                    "classes": TARGET_CLASSES,
                    "dataset": "Combined",
                    "feature_type": feat_name,
                    "best_model_name": comb_name,
                    "val_macro_f1": round(comb_val_f1, 4),
                },
                models_dir / f"Combined_{feat_name}.joblib",
            )

            for test_ds_name, test_ds in [("DiffusionFER", dif), ("FER2013", fer)]:
                te_mask = test_ds["splits"] == "test"
                preds = comb_model.predict(test_ds[feat_name][te_mask])
                cross_rows.append({
                    "Train_On": f"Combined ({comb_name})",
                    "Test_On": test_ds_name,
                    "Head": feat_name,
                    "Test_Macro_F1": round(f1_score(test_ds["labels"][te_mask], preds, labels=TARGET_CLASSES, average="macro"), 4),
                })

        cross_df = pd.DataFrame(cross_rows)
        cross_df.to_csv(results_dir / "cross_dataset_summary.csv", index=False)
        print(cross_df.to_string(index=False))

    print(f"\nSaved models to: {models_dir}")
    print(f"Saved tables, per-class reports & confusion matrices to: {results_dir}")


if __name__ == "__main__":
    main()