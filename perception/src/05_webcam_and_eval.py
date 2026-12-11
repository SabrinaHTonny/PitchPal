import argparse
import json
import os
import platform
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

DINOV2_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

YUNET_URLS = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]


def ensure_yunet_model(models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    yunet_path = models_dir / "face_detection_yunet_2023mar.onnx"
    if yunet_path.exists() and yunet_path.stat().st_size > 50_000:
        return yunet_path

    print("Downloading OpenCV YuNet face detector (~233 KB)...")
    for url in YUNET_URLS:
        try:
            urllib.request.urlretrieve(url, yunet_path)
            if yunet_path.exists() and yunet_path.stat().st_size > 50_000:
                print(f"Saved YuNet detector to: {yunet_path}")
                return yunet_path
        except Exception as exc:
            print(f"Download attempt failed ({url}): {exc}")

    raise RuntimeError(
        "Could not download face_detection_yunet_2023mar.onnx automatically. "
        "Please download it manually from Hugging Face (opencv/face_detection_yunet) "
        f"and place it at {yunet_path}."
    )


def pool_2x2_patches(patch_tokens: torch.Tensor) -> torch.Tensor:
    bsz, num_patches, dim = patch_tokens.shape
    grid_size = int(num_patches ** 0.5)
    half = grid_size // 2
    grid = patch_tokens.reshape(bsz, grid_size, grid_size, dim)
    tl = grid[:, :half, :half, :].mean(dim=(1, 2))
    tr = grid[:, :half, half:, :].mean(dim=(1, 2))
    bl = grid[:, half:, :half, :].mean(dim=(1, 2))
    br = grid[:, half:, half:, :].mean(dim=(1, 2))
    return torch.cat([tl, tr, bl, br], dim=-1)


def write_ipc_state(ipc_path: Path, payload: dict):
    """Atomic JSON write so Furhat's bridge never reads a half-written file."""
    tmp_path = ipc_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.replace(tmp_path, ipc_path)
    except PermissionError:
        pass


def count_switches(labels: list[str]) -> int:
    valid = [lbl for lbl in labels if lbl != "unavailable"]
    if len(valid) < 2:
        return 0
    return sum(1 for i in range(1, len(valid)) if valid[i] != valid[i - 1])


def main():
    parser = argparse.ArgumentParser(description="PitchPal Live Perception & Metric 2 Benchmark")
    parser.add_argument("--model", type=str, default="perception/models/Combined_Patch2x2.joblib")
    parser.add_argument("--target-fps", type=float, default=4.0, help="Target inference rate (spec: 3-5 FPS)")
    parser.add_argument("--conf-thresh", type=float, default=0.40, help="Minimum confidence for a valid cue")
    parser.add_argument("--ema-alpha", type=float, default=0.35, help="Temporal EMA smoothing factor (lower = smoother)")
    parser.add_argument("--max-age-ms", type=float, default=1500.0, help="Staleness threshold in ms")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV preview window")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return

    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    feature_type = bundle["feature_type"]  # "CLS" or "Patch2x2"
    classes = list(pipeline.classes_)      # Exact probability order used by scikit-learn

    print(f"Loaded model: {model_path.name} ({feature_type}, {bundle.get('best_model_name')})")
    yunet_path = ensure_yunet_model(Path("perception/models"))

    print("Loading frozen DINOv2 ViT-S/14 backbone...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    cam_fps = cap.get(cv2.CAP_PROP_FPS)

    face_detector = cv2.FaceDetectorYN.create(
        str(yunet_path),
        "",
        (cam_w, cam_h),
        score_threshold=0.70,
        nms_threshold=0.30,
        top_k=5000,
    )

    results_dir = Path("perception/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    ipc_path = results_dir / "latest_expression.json"

    ema_probs = None
    min_interval = 1.0 / max(args.target_fps, 0.5)
    last_tick = 0.0
    last_valid_ts = None

    records = []
    change_markers = []  # Timestamps when user presses 'm' to mark a deliberate expression change

    win_name = f"PitchPal Perception ({model_path.stem})"
    window_shown = False
    if not args.no_display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    print("\n=== Live Webcam Running ===")
    print("Controls (click the video window first):")
    print("  [m] Mark a deliberate expression change (to measure filter response delay)")
    print("  [q / Esc / X] Stop and save Metric 2 latency & temporal stability report")
    print("  [Ctrl + C in terminal] Also stops cleanly and saves the report\n")

    start_wall = time.perf_counter()
    try:
        while True:
            now = time.perf_counter()
            if now - last_tick < min_interval:
                if not args.no_display:
                    key = cv2.waitKey(10) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):  # q, Q, or Esc
                        break
                    elif key in (ord("m"), ord("M")):
                        change_markers.append(time.perf_counter())
                        print("  -> Marked deliberate expression change!")
                    if window_shown and cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                else:
                    time.sleep(0.01)
                continue

            last_tick = now
            t_capture = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                continue

            h_img, w_img = frame.shape[:2]
            face_detector.setInputSize((w_img, h_img))
            _, dets = face_detector.detect(frame)

            faces = []
            if dets is not None:
                for det in dets:
                    fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                    if fw >= 60 and fh >= 60:
                        faces.append((fx, fy, fw, fh))

            status = "ok"
            raw_label = "unavailable"
            raw_conf = 0.0
            filt_label = "unavailable"
            filt_conf = 0.0
            valid = False

            if len(faces) == 0:
                status = "no_face"
                ema_probs = None
            elif len(faces) > 1:
                status = "multiple_faces"
                ema_probs = None
            else:
                x, y, w, h = faces[0]
                # Slight 10% padding around detected face box
                pad_x, pad_y = int(0.1 * w), int(0.1 * h)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(w_img, x + w + pad_x), min(h_img, y + h + pad_y)

                if x2 <= x1 or y2 <= y1:
                    status = "no_face"
                    ema_probs = None
                else:
                    face_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                    tensor = DINOV2_TRANSFORM(Image.fromarray(face_rgb)).unsqueeze(0)

                    with torch.inference_mode():
                        feats = backbone.forward_features(tensor)
                        if feature_type == "CLS":
                            vec = feats["x_norm_clstoken"].cpu().numpy()
                        else:
                            vec = pool_2x2_patches(feats["x_norm_patchtokens"]).cpu().numpy()

                    probs = pipeline.predict_proba(vec)[0]
                    raw_idx = int(np.argmax(probs))
                    raw_conf = float(probs[raw_idx])
                    raw_label = classes[raw_idx] if raw_conf >= args.conf_thresh else "unavailable"

                    # Temporal EMA filtering on the exact same probability stream
                    if ema_probs is None:
                        ema_probs = probs.copy()
                    else:
                        ema_probs = args.ema_alpha * probs + (1.0 - args.ema_alpha) * ema_probs

                    filt_idx = int(np.argmax(ema_probs))
                    filt_conf = float(ema_probs[filt_idx])
                    if filt_conf >= args.conf_thresh:
                        filt_label = classes[filt_idx]
                        valid = True
                        last_valid_ts = time.perf_counter()
                    else:
                        status = "low_confidence"

                    if not args.no_display:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0) if valid else (0, 165, 255), 2)

            t_done = time.perf_counter()
            latency_ms = (t_done - t_capture) * 1000.0
            age_ms = 0.0 if last_valid_ts is None else (t_done - last_valid_ts) * 1000.0
            stale = (last_valid_ts is None) or (age_ms > args.max_age_ms)

            ipc_payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": model_path.stem,
                "feature_type": feature_type,
                "valid": bool(valid and not stale),
                "stale": bool(stale),
                "status": status,
                "label_filtered": filt_label,
                "confidence_filtered": round(filt_conf, 4),
                "label_raw": raw_label,
                "confidence_raw": round(raw_conf, 4),
                "latency_ms": round(latency_ms, 2),
                "prediction_age_ms": round(age_ms, 2),
            }
            write_ipc_state(ipc_path, ipc_payload)

            records.append({
                "t_sec": t_done - start_wall,
                "perf_ts": t_done,
                "status": status,
                "valid": valid,
                "raw_label": raw_label,
                "raw_conf": raw_conf,
                "filt_label": filt_label,
                "filt_conf": filt_conf,
                "latency_ms": latency_ms,
                "age_ms": age_ms,
            })

            if not args.no_display:
                cv2.rectangle(frame, (0, 0), (w_img, 68), (0, 0, 0), -1)  # Dark banner for readable text
                line1 = f"Filtered: {filt_label} ({filt_conf:.2f}) | Status: {status}"
                line2 = f"Raw: {raw_label} ({raw_conf:.2f}) | Latency: {latency_ms:.0f} ms"
                cv2.putText(frame, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if valid else (0, 165, 255), 2)
                cv2.putText(frame, line2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(frame, "[m] mark change  [q / Esc / X] quit & report", (10, h_img - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.imshow(win_name, frame)
                window_shown = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("m"), ord("M")):
                    change_markers.append(time.perf_counter())
                    print("  -> Marked deliberate expression change!")
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        print("\nStopped via Ctrl+C — saving Metric 2 report...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if not records:
        print("No frames recorded.")
        return

    df = pd.DataFrame(records)
    total_dur = max(df["t_sec"].iloc[-1], 1e-6)
    effective_fps = len(df) / total_dur
    median_lat = float(df["latency_ms"].median())
    p95_lat = float(df["latency_ms"].quantile(0.95))
    valid_cov = float(df["valid"].mean() * 100.0)

    raw_sw = count_switches(df["raw_label"].tolist())
    filt_sw = count_switches(df["filt_label"].tolist())
    sw_reduction = ((raw_sw - filt_sw) / raw_sw * 100.0) if raw_sw > 0 else 0.0

    # Measure response delay after deliberate [m] markers (time until filtered label changes)
    response_delays_ms = []
    for m_ts in change_markers:
        before = df[(df["perf_ts"] <= m_ts) & (df["filt_label"] != "unavailable")]
        after = df[(df["perf_ts"] > m_ts) & (df["filt_label"] != "unavailable")]
        if not before.empty and not after.empty:
            prev_lbl = before["filt_label"].iloc[-1]
            changed = after[after["filt_label"] != prev_lbl]
            if not changed.empty:
                response_delays_ms.append(round((changed["perf_ts"].iloc[0] - m_ts) * 1000.0, 1))

    summary = {
        "model": model_path.stem,
        "feature_type": feature_type,
        "face_detector": "OpenCV FaceDetectorYN (YuNet 2023mar)",
        "system": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_cores": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "camera_resolution": f"{cam_w}x{cam_h}",
            "camera_reported_fps": cam_fps,
        },
        "frames_evaluated": len(df),
        "duration_sec": round(total_dur, 2),
        "effective_fps": round(effective_fps, 2),
        "median_latency_ms": round(median_lat, 1),
        "p95_latency_ms": round(p95_lat, 1),
        "valid_output_coverage_pct": round(valid_cov, 1),
        "raw_label_switches": raw_sw,
        "filtered_label_switches": filt_sw,
        "switch_reduction_pct": round(sw_reduction, 1),
        "response_delays_after_mark_ms": response_delays_ms,
    }

    log_path = results_dir / f"webcam_log_{model_path.stem}.csv"
    bench_path = results_dir / f"webcam_benchmark_{model_path.stem}.json"
    df.drop(columns=["perf_ts"]).to_csv(log_path, index=False)
    bench_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== METRIC 2: LATENCY & TEMPORAL STABILITY SUMMARY ===")
    print(f"Model:                  {model_path.stem} ({feature_type})")
    print(f"Frames / Duration:      {len(df)} frames over {total_dur:.1f}s ({effective_fps:.2f} FPS)")
    print(f"Median / p95 Latency:   {median_lat:.1f} ms / {p95_lat:.1f} ms  (Target: <= 500 ms)")
    print(f"Valid-Output Coverage:  {valid_cov:.1f}%")
    print(f"Label Switches:         Raw = {raw_sw}  ->  Filtered = {filt_sw}  ({sw_reduction:.1f}% fewer switches; Target: >= 50%)")
    if response_delays_ms:
        print(f"Response Delays ([m]):  {response_delays_ms} ms (median {np.median(response_delays_ms):.1f} ms)")
    print(f"\nSaved full log to:      {log_path}")
    print(f"Saved benchmark JSON:   {bench_path}")
    print(f"Latest IPC JSON state:  {ipc_path}")


if __name__ == "__main__":
    main()