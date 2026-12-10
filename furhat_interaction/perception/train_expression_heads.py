from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = (
    PROJECT_ROOT
    / "perception"
    / "features"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "perception"
    / "models"
)

RANDOM_SEED = 42

CLASS_NAMES = {
    0: "neutral",
    1: "happy",
    2: "sad",
    3: "surprise",
    4: "fear",
    5: "disgust",
    6: "angry",
}


# ============================================================
# Loading
# ============================================================

def load_features(split_name: str):
    path = FEATURE_DIR / f"{split_name}_features.npz"

    data = np.load(
        path,
        allow_pickle=True,
    )

    return {
        "image_path": data["image_path"],
        "expression": data["expression"],
        "cls_features": data["cls_features"],
        "patch_2x2_features": data["patch_2x2_features"],
    }


# ============================================================
# Training
# ============================================================

def train_classifier(
    x_train,
    y_train,
):
    """
    Multinomial logistic regression.

    The same classifier configuration is used for both
    DINOv2 representations.
    """

    classifier = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=RANDOM_SEED,
    )

    classifier.fit(
        x_train,
        y_train,
    )

    return classifier


# ============================================================
# Evaluation
# ============================================================

def evaluate_classifier(
    classifier,
    x,
    y,
    split_name,
):
    predictions = classifier.predict(x)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        y,
        predictions,
        labels=list(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=list(CLASS_NAMES.keys()),
    )

    print()
    print("=" * 60)
    print(split_name)
    print("=" * 60)

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print()
    print("Per-class metrics:")

    for class_id, class_name in CLASS_NAMES.items():

        metrics = report[class_name]

        print(
            f"  {class_name:8s} "
            f"precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} "
            f"f1={metrics['f1-score']:.4f}"
        )

    print()
    print("Confusion matrix:")
    print(matrix)

    return {
        "split": split_name,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


# ============================================================
# Main experiment
# ============================================================

def run_experiment(
    representation_name,
    feature_key,
    train_data,
    validation_data,
    test_data,
):
    print()
    print("#" * 60)
    print(f"EXPERIMENT: {representation_name}")
    print("#" * 60)

    x_train = train_data[feature_key]
    y_train = train_data["expression"]

    x_validation = validation_data[feature_key]
    y_validation = validation_data["expression"]

    x_test = test_data[feature_key]
    y_test = test_data["expression"]

    print()
    print("Training shape:", x_train.shape)
    print("Validation shape:", x_validation.shape)
    print("Test shape:", x_test.shape)

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    classifier = train_classifier(
        x_train,
        y_train,
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    validation_metrics = evaluate_classifier(
        classifier,
        x_validation,
        y_validation,
        "Validation",
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    test_metrics = evaluate_classifier(
        classifier,
        x_test,
        y_test,
        "Held-out Test",
    )

    # --------------------------------------------------------
    # Save classifier
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODEL_DIR
        / f"{representation_name}_classifier.joblib"
    )

    joblib.dump(
        classifier,
        model_path,
    )

    print()
    print("Saved classifier:")
    print(model_path)

    return {
        "representation": representation_name,
        "feature_dimension": int(
            x_train.shape[1]
        ),
        "validation": validation_metrics,
        "test": test_metrics,
        "model_path": str(model_path),
    }


def main():

    print("=" * 60)
    print("PitchPal — Expression Classifier Training")
    print("=" * 60)

    print()
    print("Loading feature files...")

    train_data = load_features("train")
    validation_data = load_features("validation")
    test_data = load_features("test")

    print("Train:", len(train_data["expression"]))
    print("Validation:", len(validation_data["expression"]))
    print("Test:", len(test_data["expression"]))

    # --------------------------------------------------------
    # Experiment 1: CLS
    # --------------------------------------------------------

    cls_results = run_experiment(
        representation_name="cls",
        feature_key="cls_features",
        train_data=train_data,
        validation_data=validation_data,
        test_data=test_data,
    )

    # --------------------------------------------------------
    # Experiment 2: 2x2 patch
    # --------------------------------------------------------

    patch_results = run_experiment(
        representation_name="patch_2x2",
        feature_key="patch_2x2_features",
        train_data=train_data,
        validation_data=validation_data,
        test_data=test_data,
    )

    # --------------------------------------------------------
    # Save experiment summary
    # --------------------------------------------------------

    results = {
        "random_seed": RANDOM_SEED,
        "classifier": {
            "type": "LogisticRegression",
            "solver": "lbfgs",
            "multi_class": "multinomial",
            "max_iter": 2000,
        },
        "classes": CLASS_NAMES,
        "experiments": [
            cls_results,
            patch_results,
        ],
    }

    output_path = (
        MODEL_DIR
        / "expression_head_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print()
    print(
        f"{'Representation':<15}"
        f"{'Validation F1':>18}"
        f"{'Test F1':>12}"
        f"{'Test Acc.':>12}"
    )

    print("-" * 60)

    print(
        f"{'CLS':<15}"
        f"{cls_results['validation']['macro_f1']:>18.4f}"
        f"{cls_results['test']['macro_f1']:>12.4f}"
        f"{cls_results['test']['accuracy']:>12.4f}"
    )

    print(
        f"{'2x2 Patch':<15}"
        f"{patch_results['validation']['macro_f1']:>18.4f}"
        f"{patch_results['test']['macro_f1']:>12.4f}"
        f"{patch_results['test']['accuracy']:>12.4f}"
    )

    print()
    print("Saved results:")
    print(output_path)

    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
