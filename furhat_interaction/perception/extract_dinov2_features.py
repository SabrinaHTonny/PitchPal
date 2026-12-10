from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_MANIFEST = (
    PROJECT_ROOT
    / "perception"
    / "diffusionfer_split_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "perception"
    / "features"
)

MODEL_NAME = "facebook/dinov2-small"

DEVICE = torch.device("cpu")

BATCH_SIZE = 8


# ============================================================
# Utilities
# ============================================================

def load_model():
    """
    Load the frozen DINOv2 ViT-S/14 backbone.
    """

    print("Loading DINOv2 processor...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    print("Loading DINOv2 model...")
    model = AutoModel.from_pretrained(MODEL_NAME)

    model.to(DEVICE)
    model.eval()

    # Freeze every parameter.
    for parameter in model.parameters():
        parameter.requires_grad = False

    print("DINOv2 loaded.")
    print("Hidden size:", model.config.hidden_size)
    print("Device:", DEVICE)

    return processor, model


def load_images(paths):
    """
    Load a batch of RGB images.
    """

    images = []

    for path in paths:
        image = Image.open(path).convert("RGB")
        images.append(image)

    return images


def extract_features(
    images,
    processor,
    model,
):
    """
    Extract:

    1. CLS token:
       shape = [batch, 384]

    2. 2x2 mean patch representation:
       shape = [batch, 1536]

    DINOv2 ViT-S/14 produces patch tokens corresponding
    to a spatial patch grid.

    The patch grid is divided into four quadrants:

        top-left      top-right

        bottom-left   bottom-right

    Each quadrant is mean-pooled independently.
    """

    inputs = processor(
        images=images,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    # --------------------------------------------------------
    # CLS token
    # --------------------------------------------------------

    cls_features = outputs.last_hidden_state[:, 0, :]

    # --------------------------------------------------------
    # Patch tokens
    # --------------------------------------------------------

    patch_tokens = outputs.last_hidden_state[:, 1:, :]

    batch_size = patch_tokens.shape[0]
    hidden_size = patch_tokens.shape[2]

    number_of_patches = patch_tokens.shape[1]

    grid_size = int(number_of_patches ** 0.5)

    if grid_size * grid_size != number_of_patches:
        raise RuntimeError(
            "Patch tokens do not form a square grid. "
            f"Number of patches: {number_of_patches}"
        )

    # [B, N, D] -> [B, H, W, D]
    patch_grid = patch_tokens.reshape(
        batch_size,
        grid_size,
        grid_size,
        hidden_size,
    )

    # --------------------------------------------------------
    # 2x2 quadrant pooling
    # --------------------------------------------------------

    midpoint = grid_size // 2

    top_left = patch_grid[
        :,
        :midpoint,
        :midpoint,
        :,
    ].mean(dim=(1, 2))

    top_right = patch_grid[
        :,
        :midpoint,
        midpoint:,
        :,
    ].mean(dim=(1, 2))

    bottom_left = patch_grid[
        :,
        midpoint:,
        :midpoint,
        :,
    ].mean(dim=(1, 2))

    bottom_right = patch_grid[
        :,
        midpoint:,
        midpoint:,
        :,
    ].mean(dim=(1, 2))

    patch_2x2_features = torch.cat(
        [
            top_left,
            top_right,
            bottom_left,
            bottom_right,
        ],
        dim=1,
    )

    return (
        cls_features.cpu().numpy(),
        patch_2x2_features.cpu().numpy(),
    )


def save_split_features(
    split_name,
    dataframe,
    processor,
    model,
):
    """
    Extract and save features for one split.
    """

    paths = dataframe["image_path"].tolist()
    labels = dataframe["expression"].to_numpy()
    sample_ids = dataframe["image_path"].tolist()

    all_cls_features = []
    all_patch_features = []

    total = len(paths)

    print()
    print("=" * 60)
    print(f"Extracting split: {split_name}")
    print(f"Samples: {total}")
    print("=" * 60)

    for start in range(0, total, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total)

        batch_paths = paths[start:end]

        images = load_images(batch_paths)

        cls_features, patch_features = extract_features(
            images,
            processor,
            model,
        )

        all_cls_features.append(cls_features)
        all_patch_features.append(patch_features)

        print(
            f"  {end:4d}/{total}",
            flush=True,
        )

    cls_features = np.concatenate(
        all_cls_features,
        axis=0,
    ).astype(np.float32)

    patch_features = np.concatenate(
        all_patch_features,
        axis=0,
    ).astype(np.float32)

    output_file = OUTPUT_DIR / f"{split_name}_features.npz"

    np.savez_compressed(
        output_file,
        image_path=np.asarray(sample_ids),
        expression=labels,
        cls_features=cls_features,
        patch_2x2_features=patch_features,
    )

    print()
    print("Saved:", output_file)
    print("CLS shape:", cls_features.shape)
    print(
        "2x2 patch shape:",
        patch_features.shape,
    )

    return {
        "split": split_name,
        "samples": total,
        "cls_shape": list(cls_features.shape),
        "patch_2x2_shape": list(
            patch_features.shape
        ),
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("PitchPal — Frozen DINOv2 Feature Extraction")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Reading split manifest:")
    print(SPLIT_MANIFEST)

    dataframe = pd.read_csv(
        SPLIT_MANIFEST
    )

    print()
    print("Total samples:", len(dataframe))
    print(
        "Splits:",
        dataframe["split"].value_counts().to_dict(),
    )

    # --------------------------------------------------------
    # Verify all files exist
    # --------------------------------------------------------

    missing = []

    for path in dataframe["image_path"]:
        if not Path(path).exists():
            missing.append(path)

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image files are missing."
        )

    print()
    print("All image files verified.")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    processor, model = load_model()

    # --------------------------------------------------------
    # Extract each split
    # --------------------------------------------------------

    summaries = []

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        split_df = dataframe[
            dataframe["split"] == split_name
        ].copy()

        split_df = split_df.sort_values(
            "image_path"
        ).reset_index(drop=True)

        summary = save_split_features(
            split_name,
            split_df,
            processor,
            model,
        )

        summaries.append(summary)

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "backbone_frozen": True,
        "hidden_size": 384,
        "cls_dimension": 384,
        "patch_2x2_dimension": 1536,
        "batch_size": BATCH_SIZE,
        "splits": summaries,
    }

    metadata_file = (
        OUTPUT_DIR
        / "feature_extraction_summary.json"
    )

    with open(
        metadata_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    print()
    print("=" * 60)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 60)
    print()
    print("Created:")
    print(
        f"  {OUTPUT_DIR}/train_features.npz"
    )
    print(
        f"  {OUTPUT_DIR}/validation_features.npz"
    )
    print(
        f"  {OUTPUT_DIR}/test_features.npz"
    )
    print(
        f"  {metadata_file}"
    )


if __name__ == "__main__":
    main()
