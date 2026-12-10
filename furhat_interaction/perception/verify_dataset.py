from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


DATASET_ROOT = (
    Path.home()
    / "Desktop"
    / "DiffusionFER"
    / "DiffusionEmotion_S"
)

CSV_PATH = DATASET_ROOT / "dataset_sheet.csv"

IMAGE_ROOT = DATASET_ROOT / "cropped_extracted"


CLASS_MAPPING = {
    0: "neutral",
    1: "happy",
    2: "sad",
    3: "surprise",
    4: "fear",
    5: "disgust",
    6: "angry",
}


def main():

    print("=" * 60)
    print("PitchPal — DiffusionFER Dataset Verification")
    print("=" * 60)

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found:\n{CSV_PATH}"
        )

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Extracted image directory not found:\n"
            f"{IMAGE_ROOT}"
        )

    df = pd.read_csv(CSV_PATH)

    required_columns = {
        "subDirectory_filePath",
        "valence",
        "arousal",
        "expression",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print(f"\nCSV: {CSV_PATH}")
    print(f"Total CSV rows: {len(df)}")

    # ------------------------------------------------------------
    # Annotation verification
    # ------------------------------------------------------------

    missing_expressions = df["expression"].isna().sum()
    missing_paths = df["subDirectory_filePath"].isna().sum()

    print(
        f"Missing expressions: {missing_expressions}"
    )

    print(
        f"Missing paths: {missing_paths}"
    )

    expression_ids = sorted(
        df["expression"].astype(int).unique()
    )

    print("\nExpression IDs:")
    print(expression_ids)

    expected_ids = sorted(CLASS_MAPPING.keys())

    if expression_ids != expected_ids:
        raise ValueError(
            "Expression IDs do not match expected "
            f"7-class mapping.\n"
            f"Expected: {expected_ids}\n"
            f"Found: {expression_ids}"
        )

    counts = (
        df["expression"]
        .astype(int)
        .value_counts()
        .sort_index()
    )

    print("\nAnnotation counts:")

    for class_id, count in counts.items():

        name = CLASS_MAPPING[int(class_id)]

        print(
            f"  {class_id}: "
            f"{name:<10} "
            f"{count:>4}"
        )

    # ------------------------------------------------------------
    # Folder agreement audit
    # ------------------------------------------------------------

    def get_folder(path_string: str) -> str:
        return Path(path_string).parent.name

    df["folder_label"] = df[
        "subDirectory_filePath"
    ].apply(get_folder)

    df["annotation_label"] = (
        df["expression"]
        .astype(int)
        .map(CLASS_MAPPING)
    )

    df["label_agrees_with_folder"] = (
        df["annotation_label"]
        == df["folder_label"]
    )

    agreements = int(
        df["label_agrees_with_folder"].sum()
    )

    disagreements = int(
        (~df["label_agrees_with_folder"]).sum()
    )

    print("\nAnnotation/path agreement:")
    print(f"  Agreements:    {agreements}")
    print(f"  Disagreements: {disagreements}")

    # ------------------------------------------------------------
    # Match CSV entries to extracted images
    # ------------------------------------------------------------

    matched_records = []
    missing_records = []

    for _, row in df.iterrows():

        relative_path = Path(
            row["subDirectory_filePath"]
        )

        # CSV path looks like:
        #
        # DiffusionEmotion_S_cropped/
        # neutral/
        # filename.png
        #
        # Extracted path is:
        #
        # cropped_extracted/
        # neutral/
        # filename.png

        if len(relative_path.parts) < 3:
            missing_records.append(
                {
                    "csv_path": str(relative_path),
                    "reason": "Unexpected path format",
                }
            )
            continue

        class_folder = relative_path.parts[-2]
        filename = relative_path.parts[-1]

        image_path = (
            IMAGE_ROOT
            / class_folder
            / filename
        )

        if image_path.exists():

            matched_records.append(
                {
                    "image_path": str(image_path),
                    "csv_path": str(relative_path),
                    "expression": int(row["expression"]),
                    "label": CLASS_MAPPING[
                        int(row["expression"])
                    ],
                    "valence": float(row["valence"]),
                    "arousal": float(row["arousal"]),
                    "folder_label": class_folder,
                    "folder_agrees": bool(
                        row["label_agrees_with_folder"]
                    ),
                }
            )

        else:

            missing_records.append(
                {
                    "csv_path": str(relative_path),
                    "reason": "Image file not found",
                }
            )

    print("\nImage matching:")
    print(
        f"  Matched: {len(matched_records)}"
    )
    print(
        f"  Missing: {len(missing_records)}"
    )

    if missing_records:

        print("\nMissing images:")

        for item in missing_records:
            print(
                f"  {item['csv_path']}"
            )

    # ------------------------------------------------------------
    # Verify extracted image count
    # ------------------------------------------------------------

    extracted_images = list(
        IMAGE_ROOT.rglob("*.png")
    )

    print("\nExtracted PNG files:")
    print(
        f"  {len(extracted_images)}"
    )

    # ------------------------------------------------------------
    # Save verified manifest
    # ------------------------------------------------------------

    output_dir = Path(__file__).parent

    manifest_path = (
        output_dir
        / "diffusionfer_verified_manifest.csv"
    )

    manifest_df = pd.DataFrame(
        matched_records
    )

    manifest_df.to_csv(
        manifest_path,
        index=False,
    )

    # ------------------------------------------------------------
    # Save missing-file report
    # ------------------------------------------------------------

    missing_path = (
        output_dir
        / "diffusionfer_missing_files.json"
    )

    with open(
        missing_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            missing_records,
            f,
            indent=2,
        )

    # ------------------------------------------------------------
    # Save dataset summary
    # ------------------------------------------------------------

    summary = {
        "dataset": "DiffusionFER",
        "total_csv_samples": int(len(df)),
        "matched_samples": int(
            len(matched_records)
        ),
        "missing_samples": int(
            len(missing_records)
        ),
        "num_classes": len(CLASS_MAPPING),
        "class_mapping": {
            str(k): v
            for k, v in CLASS_MAPPING.items()
        },
        "class_counts_csv": {
            str(int(k)): int(v)
            for k, v in counts.items()
        },
        "annotation_folder_agreements": agreements,
        "annotation_folder_disagreements": disagreements,
        "extracted_png_files": len(
            extracted_images
        ),
    }

    summary_path = (
        output_dir
        / "dataset_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print("\nCreated:")

    print(
        f"  {manifest_path}"
    )

    print(
        f"  {missing_path}"
    )

    print(
        f"  {summary_path}"
    )

    print("\n" + "=" * 60)
    print("DATASET VERIFICATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()