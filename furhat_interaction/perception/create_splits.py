from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

PROJECT_ROOT = Path(__file__).parent

MANIFEST_PATH = (
    PROJECT_ROOT / "diffusionfer_verified_manifest.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "diffusionfer_split_manifest.csv"
)

SUMMARY_PATH = (
    PROJECT_ROOT / "split_summary.json"
)


def main():

    print("=" * 60)
    print("PitchPal — DiffusionFER Reproducible Split")
    print("=" * 60)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Verified manifest not found:\n{MANIFEST_PATH}"
        )

    df = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "image_path",
        "expression",
        "label",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print(f"\nTotal verified samples: {len(df)}")

    # ----------------------------------------------------------
    # First split: 70% train, 30% temporary
    # ----------------------------------------------------------

    train_df, temporary_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["expression"],
    )

    # ----------------------------------------------------------
    # Second split: 15% validation, 15% test
    # ----------------------------------------------------------

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temporary_df["expression"],
    )

    # ----------------------------------------------------------
    # Assign split names
    # ----------------------------------------------------------

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    validation_df["split"] = "validation"
    test_df["split"] = "test"

    split_df = pd.concat(
        [
            train_df,
            validation_df,
            test_df,
        ],
        ignore_index=True,
    )

    # ----------------------------------------------------------
    # Deterministic ordering
    # ----------------------------------------------------------

    split_df = split_df.sort_values(
        by="image_path"
    ).reset_index(drop=True)

    # ----------------------------------------------------------
    # Safety checks
    # ----------------------------------------------------------

    if len(split_df) != len(df):
        raise RuntimeError(
            "Split manifest has a different number "
            "of samples than the verified manifest."
        )

    if split_df["image_path"].duplicated().any():
        raise RuntimeError(
            "Duplicate image paths detected."
        )

    if split_df["image_path"].isna().any():
        raise RuntimeError(
            "Missing image path detected."
        )

    expected_splits = {
        "train",
        "validation",
        "test",
    }

    actual_splits = set(
        split_df["split"].unique()
    )

    if actual_splits != expected_splits:
        raise RuntimeError(
            f"Unexpected split labels: {actual_splits}"
        )

    # Verify that every image still exists.

    missing_images = []

    for image_path in split_df["image_path"]:

        if not Path(image_path).exists():
            missing_images.append(image_path)

    if missing_images:
        raise RuntimeError(
            f"{len(missing_images)} images are missing."
        )

    # ----------------------------------------------------------
    # Save split manifest
    # ----------------------------------------------------------

    split_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ----------------------------------------------------------
    # Split sizes
    # ----------------------------------------------------------

    print("\nSplit sizes:")

    split_sizes = {}

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        count = int(
            (
                split_df["split"]
                == split_name
            ).sum()
        )

        split_sizes[split_name] = count

        print(
            f"  {split_name:<10}: {count:>4}"
        )

    # ----------------------------------------------------------
    # Class distribution
    # ----------------------------------------------------------

    print("\nClass distribution by split:")

    class_distribution = {}

    labels = sorted(
        split_df["label"].unique()
    )

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        class_distribution[split_name] = {}

        subset = split_df[
            split_df["split"] == split_name
        ]

        for label in labels:

            count = int(
                (
                    subset["label"] == label
                ).sum()
            )

            class_distribution[
                split_name
            ][label] = count

    distribution_table = pd.DataFrame(
        class_distribution
    ).T

    print(
        distribution_table.to_string()
    )

    # ----------------------------------------------------------
    # Save summary
    # ----------------------------------------------------------

    summary = {
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
        "total_samples": int(len(split_df)),
        "split_sizes": split_sizes,
        "class_distribution": {
            str(split_name): {
                str(label): int(count)
                for label, count
                in class_distribution[
                    split_name
                ].items()
            }
            for split_name
            in class_distribution
        },
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print("\nCreated:")
    print(f"  {OUTPUT_PATH}")
    print(f"  {SUMMARY_PATH}")

    print("\n" + "=" * 60)
    print("SPLIT CREATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()