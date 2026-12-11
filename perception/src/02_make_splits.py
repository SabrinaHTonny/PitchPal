from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Your 5 target emotions from Objective 1 of the project spec
TARGET_CLASSES = ["happy", "neutral", "fear", "sad", "angry"]

# Balanced per-class caps so DINOv2 feature extraction runs in ~2-3 mins on laptop CPU
# (Set to None if you want to use 100% of every image)
MAX_PER_CLASS = {"train": 600, "val": 150, "test": 150}
RANDOM_SEED = 42


def collect_fer2013(fer_dir: Path) -> pd.DataFrame:
    """Reads FER2013 train/ and test/ folders and keeps only the 5 target classes."""
    rows = []
    if not fer_dir.exists():
        return pd.DataFrame()

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for split_folder in ["train", "test"]:
        split_path = fer_dir / split_folder
        if not split_path.exists():
            continue
        for label in TARGET_CLASSES:
            class_dir = split_path / label
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in img_exts:
                    rows.append({
                        "dataset": "FER2013",
                        "orig_split": split_folder,
                        "filepath": str(img_path.as_posix()),
                        "label": label,
                    })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Split original 'train' into 80% train and 20% val (stratified by emotion)
    train_full = df[df["orig_split"] == "train"].copy()
    test_df = df[df["orig_split"] == "test"].copy()
    test_df["split"] = "test"

    train_df, val_df = train_test_split(
        train_full,
        test_size=0.20,
        stratify=train_full["label"],
        random_state=RANDOM_SEED,
    )
    train_df = train_df.copy()
    val_df = val_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Apply balanced per-class cap so CPU extraction is fast and class-balanced
    sampled_parts = []
    for split_name, cap in MAX_PER_CLASS.items():
        sub = combined[combined["split"] == split_name]
        if cap is not None:
            for lbl in TARGET_CLASSES:
                g = sub[sub["label"] == lbl]
                if not g.empty:
                    sampled_parts.append(
                        g.sample(n=min(len(g), cap), random_state=RANDOM_SEED)
                    )
        else:
            sampled_parts.append(sub)

    return pd.concat(sampled_parts, ignore_index=True)[["dataset", "split", "label", "filepath"]]


def collect_diffusionfer(diff_dir: Path) -> pd.DataFrame:
    """Reads DiffusionFER if present (supports folder-per-class or CSV label layouts)."""
    if not diff_dir.exists():
        return pd.DataFrame()

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    rows = []

    # Case 1: Subfolders named after emotions (e.g., happy/, sad/, ...)
    for img_path in sorted(diff_dir.rglob("*")):
        if img_path.suffix.lower() in img_exts:
            parent_label = img_path.parent.name.lower()
            if parent_label in TARGET_CLASSES:
                rows.append({
                    "dataset": "DiffusionFER",
                    "filepath": str(img_path.as_posix()),
                    "label": parent_label,
                })

    # Case 2: CSV annotation files if images are in flat folders
    if not rows:
        all_imgs = {p.name: str(p.as_posix()) for p in diff_dir.rglob("*") if p.suffix.lower() in img_exts}
        for csv_path in sorted(diff_dir.rglob("*.csv")):
            cdf = pd.read_csv(csv_path)
            cols_lower = {c.lower(): c for c in cdf.columns}
            img_col = next((cols_lower[k] for k in ["image", "img", "filename", "file", "path", "subdirectory_filepath"] if k in cols_lower), None)
            lbl_col = next((cols_lower[k] for k in ["label", "emotion", "expression", "exp"] if k in cols_lower), None)
            if img_col and lbl_col:
                for _, r in cdf.iterrows():
                    lbl = str(r[lbl_col]).strip().lower()
                    fname = Path(str(r[img_col])).name
                    if lbl in TARGET_CLASSES and fname in all_imgs:
                        rows.append({
                            "dataset": "DiffusionFER",
                            "filepath": all_imgs[fname],
                            "label": lbl,
                        })

    df = pd.DataFrame(rows).drop_duplicates(subset=["filepath"])
    if df.empty:
        return df

    # 70% train / 15% val / 15% test stratified split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=RANDOM_SEED
    )
    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy();     val_df["split"] = "val"
    test_df = test_df.copy();   test_df["split"] = "test"

    return pd.concat([train_df, val_df, test_df], ignore_index=True)[["dataset", "split", "label", "filepath"]]


def main():
    base = Path("perception/data")
    out_dir = Path("perception/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    fer_df = collect_fer2013(base / "FER2013")
    diff_df = collect_diffusionfer(base / "DiffusionFER")

    if fer_df.empty and diff_df.empty:
        print("No valid images found in FER2013 or DiffusionFER.")
        return

    manifest = pd.concat([fer_df, diff_df], ignore_index=True)
    manifest_path = out_dir / "split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"Saved split manifest to: {manifest_path}")
    print("\n=== Counts by Dataset, Split, and Emotion ===")
    summary = pd.crosstab([manifest["dataset"], manifest["split"]], manifest["label"], margins=True)
    print(summary)


if __name__ == "__main__":
    main()