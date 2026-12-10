from __future__ import annotations

import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from perception.expression_ipc import ExpressionIPCClient


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "perception"
    / "models"
    / "5class_patch_2x2_classifier.joblib"
)

DINO_MODEL_NAME = "facebook/dinov2-small"

CAMERA_INDEX = 0

CONFIDENCE_THRESHOLD = 0.70

MAX_PREDICTION_AGE_SECONDS = 0.50

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "neutral",
    1: "happy",
    2: "sad",
    4: "fear",
    6: "angry",
}

IPC_HOST = "127.0.0.1"
IPC_PORT = 8765


# ============================================================
# DINOv2
# ============================================================

def load_dinov2():

    print("Loading DINOv2 processor...")

    processor = AutoImageProcessor.from_pretrained(
        DINO_MODEL_NAME
    )

    print("Loading DINOv2 model...")

    model = AutoModel.from_pretrained(
        DINO_MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print("DINOv2 ready.")

    return processor, model


# ============================================================
# Feature extraction
# ============================================================

def extract_patch_features(
    frame,
    processor,
    model,
):
    """
    Convert one OpenCV BGR frame into the 1536-dimensional
    2x2 mean-patch DINOv2 representation.
    """

    # OpenCV -> RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB,
    )

    image = Image.fromarray(rgb)

    inputs = processor(
        images=image,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    patch_tokens = outputs.last_hidden_state[:, 1:, :]

    batch_size = patch_tokens.shape[0]
    hidden_size = patch_tokens.shape[2]

    number_of_patches = patch_tokens.shape[1]

    grid_size = int(
        number_of_patches ** 0.5
    )

    if grid_size * grid_size != number_of_patches:
        raise RuntimeError(
            "DINOv2 patch tokens do not form "
            f"a square grid: {number_of_patches}"
        )

    patch_grid = patch_tokens.reshape(
        batch_size,
        grid_size,
        grid_size,
        hidden_size,
    )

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

    features = torch.cat(
        [
            top_left,
            top_right,
            bottom_left,
            bottom_right,
        ],
        dim=1,
    )

    return features.cpu().numpy()


# ============================================================
# Prediction
# ============================================================

def predict_expression(
    features,
    classifier,
):
    """
    Return:
        label
        confidence
        class probabilities
    """

    probabilities = classifier.predict_proba(
        features
    )[0]

    best_index = int(
        np.argmax(probabilities)
    )

    class_id = int(
        classifier.classes_[best_index]
    )

    confidence = float(
        probabilities[best_index]
    )

    label = CLASS_NAMES[class_id]

    return (
        label,
        confidence,
        probabilities,
    )


# ============================================================
# Freshness
# ============================================================

def is_fresh(
    prediction_timestamp,
    now,
):
    age = now - prediction_timestamp

    return (
        0 <= age <= MAX_PREDICTION_AGE_SECONDS
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("PitchPal — Real-Time Expression Perception")
    print("=" * 60)

    print()
    print("Model:", MODEL_PATH)
    print("Device:", DEVICE)

    # --------------------------------------------------------
    # Load classifier
    # --------------------------------------------------------

    classifier = joblib.load(
        MODEL_PATH
    )

    print()
    print("Classifier loaded.")
    print("Classes:", classifier.classes_)
    print(
        "Features:",
        classifier.n_features_in_,
    )

    # --------------------------------------------------------
    # Connect IPC
    # --------------------------------------------------------

    ipc_client = ExpressionIPCClient(
        host=IPC_HOST,
        port=IPC_PORT,
    )

    ipc_client.connect()

    # --------------------------------------------------------
    # Load DINOv2
    # --------------------------------------------------------

    processor, dino_model = load_dinov2()

    # --------------------------------------------------------
    # Open webcam
    # --------------------------------------------------------

    print()
    print(
        f"Opening webcam {CAMERA_INDEX}..."
    )

    camera = cv2.VideoCapture(
        CAMERA_INDEX
    )

    if not camera.isOpened():
        ipc_client.close()

        raise RuntimeError(
            f"Could not open webcam {CAMERA_INDEX}."
        )

    print("Webcam opened.")
    print()
    print("Controls:")
    print("  q = quit")
    print()
    print(
        "No webcam frames are saved."
    )

    last_prediction = None
    last_confidence = 0.0
    last_prediction_timestamp = None

    frame_count = 0

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print(
                    "Could not read webcam frame."
                )
                break

            frame_count += 1

            capture_timestamp = time.time()

            # ------------------------------------------------
            # Run perception
            # ------------------------------------------------

            features = extract_patch_features(
                frame,
                processor,
                dino_model,
            )

            label, confidence, probabilities = (
                predict_expression(
                    features,
                    classifier,
                )
            )

            prediction_timestamp = time.time()

            # ------------------------------------------------
            # Store latest prediction
            # ------------------------------------------------

            last_prediction = label
            last_confidence = confidence
            last_prediction_timestamp = (
                prediction_timestamp
            )

            # ------------------------------------------------
            # Send expression metadata through IPC
            # ------------------------------------------------

            ipc_client.send(
                label=label,
                confidence=confidence,
                timestamp=prediction_timestamp,
            )

            # ------------------------------------------------
            # Freshness check
            # ------------------------------------------------

            now = time.time()

            fresh = is_fresh(
                last_prediction_timestamp,
                now,
            )

            reliable = (
                fresh
                and confidence >= CONFIDENCE_THRESHOLD
            )

            capture_to_prediction = (
                prediction_timestamp
                - capture_timestamp
            )

            # ------------------------------------------------
            # Terminal metadata
            # ------------------------------------------------

            print(
                f"[Expression] "
                f"timestamp={prediction_timestamp:.3f} "
                f"label={label:<8s} "
                f"confidence={confidence:.3f} "
                f"fresh={fresh} "
                f"reliable={reliable} "
                f"latency={capture_to_prediction:.3f}s",
                flush=True,
            )

            # ------------------------------------------------
            # Display
            # ------------------------------------------------

            display = frame.copy()

            if reliable:
                status = "RELIABLE"
            else:
                status = "UNCERTAIN"

            text = (
                f"{label} "
                f"{confidence:.2f} "
                f"[{status}]"
            )

            cv2.putText(
                display,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                display,
                f"Latency: "
                f"{capture_to_prediction:.3f}s",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                display,
                "Press q to quit",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(
                "PitchPal Expression Perception",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        ipc_client.close()

        print()
        print("=" * 60)
        print("Webcam perception stopped.")
        print("=" * 60)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
