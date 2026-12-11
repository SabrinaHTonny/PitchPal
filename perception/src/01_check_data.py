import time
from pathlib import Path
import cv2
import pandas as pd
import torch


def inspect_folder(name: str, folder: Path):
    print(f"\n=== {name} ({folder}) ===")
    if not folder.exists():
        print("NOT FOUND YET — please place the extracted dataset here.")
        return

    subfolders = sorted(p.name for p in folder.iterdir() if p.is_dir())
    print(f"Subfolders: {subfolders}")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [p for p in folder.rglob("*") if p.suffix.lower() in img_exts]
    csvs = sorted(folder.rglob("*.csv"))
    print(f"Total images found: {len(images)}")
    if images:
        print(f"Example image: {images[0].relative_to(folder)}")

    for csv_path in csvs[:3]:
        df = pd.read_csv(csv_path)
        print(f"CSV: {csv_path.relative_to(folder)} -> shape={df.shape}, cols={list(df.columns)}")
        print(df.head(2))


def main():
    print("=== System Check ===")
    print(f"PyTorch: {torch.__version__} | OpenCV: {cv2.__version__}")

    cap = cv2.VideoCapture(0)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    print("Webcam:", f"PASSED ({frame.shape[1]}x{frame.shape[0]})" if ok else "NOT DETECTED")

    base = Path("perception/data")
    inspect_folder("DiffusionFER", base / "DiffusionFER")
    inspect_folder("FER2013", base / "FER2013")


if __name__ == "__main__":
    main()