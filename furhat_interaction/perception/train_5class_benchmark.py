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

FEATURE_DIR = PROJECT_ROOT / "perception" / "features"
MODEL_DIR = PROJECT_ROOT / "perception" / "models"

RANDOM_SEED = 42

# Original project benchmark:
# neutral, happy, sad, fear, angry
KEEP_CLASSES = [0, 1, 2, 4, 6]

CLASS_NAMES = {
    0: "neutral",
    1: "happy",
    2: "sad",
    4: "fear",
    6: "angry",
}


# ============================================================
# Loading
# ============================================================

def load_split(split_name: str):
    path = FEATURE_DIR / f"{split_name}_features.npz"

    data = np.load(
        path,
        allow_pickle=True,
    )

    return {
        "expression": data["expression"],
        "cls_features": data["cls_features"],
        "patch_2x2_features": data["patch_2x2_features"],
    }


# ============================================================
# Filter to five classes
# ============================================================

def filter_five_classes(data):

    mask = np.isin(
        data["expression"],
        KEEP_CLASSES,
    )

    return {
        "expression": data["expression"][mask],
        "cls_features": data["cls_features"][mask],
        "patch_2x2_features": data["patch_2x2_features"][mask],
    }


# ============================================================
# Train
# ============================================================

def train_classifier(x, y):

    classifier = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=RANDOM_SEED,
    )

    classifier.fit(x, y)

    return classifier


# ============================================================
# Evaluate
# ============================================================

def evaluate(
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

    report = classification_report(
        y,
        predictions,
        labels=KEEP_CLASSES,
        target_names=[
            CLASS_NAMES[i]
            for i in KEEP_CLASSES
        ],
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=KEEP_CLASSES,
    )

    print()
    print("=" * 60)
    print(split_name)
    print("=" * 60)

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Macro F1: {macro_f1:.4f}"
    )

    print()
    print("Per-class F1:")

    for class_id in KEEP_CLASSES:

        name = CLASS_NAMES[class_id]

        print(
            f"  {name:8s}: "
            f"{report[name]['f1-score']:.4f}"
        )

    print()
    print("Confusion matrix:")

    print(matrix)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


# ============================================================
# Experiment
# ============================================================

def run_experiment(
    name,
    feature_key,
    train,
    validation,
    test,
):

    print()
    print("#" * 60)
    print(name)
    print("#" * 60)

    x_train = train[feature_key]
    y_train = train["expression"]

    x_validation = validation[feature_key]
    y_validation = validation["expression"]

    x_test = test[feature_key]
    y_test = test["expression"]

    print()
    print("Training:", x_train.shape)
    print("Validation:", x_validation.shape)
    print("Test:", x_test.shape)

    classifier = train_classifier(
        x_train,
        y_train,
    )

    validation_results = evaluate(
        classifier,
        x_validation,
        y_validation,
        "Validation",
    )

    test_results = evaluate(
        classifier,
        x_test,
        y_test,
        "Held-out Test",
    )

    model_path = (
        MODEL_DIR
        / f"5class_{name}_classifier.joblib"
    )

    joblib.dump(
        classifier,
        model_path,
    )

    print()
    print("Saved:", model_path)

    return {
        "representation": name,
        "validation": validation_results,
        "test": test_results,
        "model_path": str(model_path),
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("PitchPal — Original 5-Class Benchmark")
    print("=" * 60)

    print()
    print("Classes:")
    print("  0 = neutral")
    print("  1 = happy")
    print("  2 = sad")
    print("  4 = fear")
    print("  6 = angry")

    print()
    print("Excluded:")
    print("  3 = surprise")
    print("  5 = disgust")

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    train = filter_five_classes(
        load_split("train")
    )

    validation = filter_five_classes(
        load_split("validation")
    )

    test = filter_five_classes(
        load_split("test")
    )

    print()
    print("5-class sample counts:")

    print(
        "  Train:",
        len(train["expression"])
    )

    print(
        "  Validation:",
        len(validation["expression"])
    )

    print(
        "  Test:",
        len(test["expression"])
    )

    # --------------------------------------------------------
    # CLS
    # --------------------------------------------------------

    cls_results = run_experiment(
        "cls",
        "cls_features",
        train,
        validation,
        test,
    )

    # --------------------------------------------------------
    # 2x2
    # --------------------------------------------------------

    patch_results = run_experiment(
        "patch_2x2",
        "patch_2x2_features",
        train,
        validation,
        test,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    results = {
        "random_seed": RANDOM_SEED,
        "classes": CLASS_NAMES,
        "excluded_classes": {
            3: "surprise",
            5: "disgust",
        },
        "classifier": {
            "type": "LogisticRegression",
            "solver": "lbfgs",
            "multi_class": "multinomial",
            "max_iter": 2000,
        },
        "experiments": [
            cls_results,
            patch_results,
        ],
    }

    output_path = (
        MODEL_DIR
        / "5class_benchmark_results.json"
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
    print("5-CLASS FINAL COMPARISON")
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
    print("Target: Macro F1 >= 0.70")

    print()
    print("Saved:")
    print(output_path)

    print()
    print("=" * 60)
    print("5-CLASS BENCHMARK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
