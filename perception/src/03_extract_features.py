import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

# Standard ImageNet preprocessing expected by DINOv2 ViT-S/14 (224 / 14 = 16x16 patches)
DINOV2_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

BATCH_SIZE = 32


class FaceManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.filepaths = df["filepath"].tolist()

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        # Convert grayscale (FER2013) or RGBA images safely to 3-channel RGB
        img = Image.open(self.filepaths[idx]).convert("RGB")
        return DINOV2_TRANSFORM(img)


def pool_2x2_patches(patch_tokens: torch.Tensor) -> torch.Tensor:
    """
    Converts (B, 256, 384) patch tokens from a 16x16 grid into
    four 8x8 quadrant averages concatenated -> (B, 1536).
    """
    bsz, num_patches, dim = patch_tokens.shape
    grid_size = int(num_patches ** 0.5)  # 16 for 224x224 input with patch size 14
    half = grid_size // 2                # 8

    grid = patch_tokens.reshape(bsz, grid_size, grid_size, dim)
    tl = grid[:, :half, :half, :].mean(dim=(1, 2))
    tr = grid[:, :half, half:, :].mean(dim=(1, 2))
    bl = grid[:, half:, :half, :].mean(dim=(1, 2))
    br = grid[:, half:, half:, :].mean(dim=(1, 2))
    return torch.cat([tl, tr, bl, br], dim=-1)


def extract_for_dataset(model, df: pd.DataFrame, dataset_name: str, out_dir: Path):
    out_path = out_dir / f"{dataset_name}_dinov2_vits14.npz"
    if out_path.exists():
        print(f"Skipping {dataset_name} — already saved at {out_path}")
        return

    loader = DataLoader(
        FaceManifestDataset(df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,  # Safest and most reliable on Windows
    )

    cls_list = []
    patch_list = []

    start = time.perf_counter()
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Extracting {dataset_name}", unit="batch"):
            feats = model.forward_features(batch)
            cls_vec = feats["x_norm_clstoken"]                        # (B, 384)
            patch_vec = pool_2x2_patches(feats["x_norm_patchtokens"]) # (B, 1536)

            cls_list.append(cls_vec.cpu().numpy().astype(np.float32))
            patch_list.append(patch_vec.cpu().numpy().astype(np.float32))

    elapsed = time.perf_counter() - start
    x_cls = np.concatenate(cls_list, axis=0)
    x_patch = np.concatenate(patch_list, axis=0)

    np.savez_compressed(
        out_path,
        X_cls=x_cls,
        X_patch2x2=x_patch,
        labels=df["label"].to_numpy(),
        splits=df["split"].to_numpy(),
        filepaths=df["filepath"].to_numpy(),
    )

    print(f"\nSaved {dataset_name} features to: {out_path}")
    print(f"  X_cls shape:      {x_cls.shape}")
    print(f"  X_patch2x2 shape: {x_patch.shape}")
    print(f"  Total time:       {elapsed:.1f}s ({(elapsed / len(df)) * 1000:.1f} ms/image)")


def main():
    manifest_path = Path("perception/results/split_manifest.csv")
    if not manifest_path.exists():
        print("Missing split_manifest.csv — run 02_make_splits.py first.")
        return

    features_dir = Path("perception/features")
    features_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)

    # Check which datasets still need feature extraction before loading DINOv2
    pending = []
    for dataset_name, group_df in manifest.groupby("dataset"):
        out_path = features_dir / f"{dataset_name}_dinov2_vits14.npz"
        if out_path.exists():
            print(f"Skipping {dataset_name} — already saved at {out_path}")
        else:
            pending.append((dataset_name, group_df.reset_index(drop=True)))

    if not pending:
        print("All datasets in split_manifest.csv are already extracted.")
        return

    print("Loading frozen DINOv2 ViT-S/14 model...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    print("Model loaded and frozen on CPU.\n")

    for dataset_name, group_df in pending:
        extract_for_dataset(model, group_df, dataset_name, features_dir)


if __name__ == "__main__":
    main()