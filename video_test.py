"""
video_test.py — Test the trained smile classifier on a video file or webcam.

Pipeline per frame:
  1. Read frame (BGR, from OpenCV)
  2. Detect faces with RetinaFace (same as crop.py)
  3. For each face: crop with margin + square + clip (same as crop.py),
     then preprocess (resize 128 + ImageNet normalize, same as dataset.py),
     then run through MobileNetV2
  4. Draw a coloured box + label on each face:
        green  = smile     (prob >= 0.5)
        red    = non-smile (prob <  0.5)
  5. Write the annotated frame to the output video

Usage:
  # video file
  python video_test.py --input my_video.mp4 --output result.mp4

  # webcam (camera index 0)
  python video_test.py --input 0

  # show frames live while processing
  python video_test.py --input my_video.mp4 --show
"""

import argparse
import os
import time
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from retinaface import RetinaFace

from model import build_model

# ======================== CONFIG ========================
CHECKPOINT_PATH   = "smile_mobilenetv2_best.pth"
IMAGE_SIZE        = 128          # MUST match training (train.py IMAGE_SIZE)
MARGIN            = 0.30         # MUST match crop.py (so crops look like training data)
MIN_CONFIDENCE    = 0.80         # RetinaFace detection threshold (a bit lower for video)
SMILE_THRESHOLD   = 0.50         # prob >= this  -> "smile"
INPUT_VIDEO       = "sad_test.mp4"
OUTPUT_VIDEO      = "result.mp4"

# ImageNet normalization (MUST match dataset.py)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# colours in BGR (OpenCV order)
COLOR_SMILE    = (0, 200, 0)     # green
COLOR_NONSMILE = (0, 0, 200)     # red
COLOR_INFO     = (255, 255, 255)
COLOR_INFO_BG  = (0, 0, 0)
# ========================================================


# --------------------------------------------------------
# Helpers (kept identical to crop.py so crops match training)
# --------------------------------------------------------
def make_square(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int, int, int]:
    """Expand a bounding box to a square centred on the face."""
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = side / 2
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


# --------------------------------------------------------
# Model loading
# --------------------------------------------------------
def load_trained_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load the checkpoint saved by train.py and return a ready-to-infer model."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Run train.py first to produce it."
        )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(num_classes=checkpoint.get("num_classes", 1), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    best_val = checkpoint.get("best_val_acc", float("nan"))
    print(f"[model] loaded checkpoint: {checkpoint_path}  (best_val_acc={best_val:.4f})")
    return model


def get_inference_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Same preprocessing as dataset.py eval transform (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# --------------------------------------------------------
# Face detection (RetinaFace) — returns list of (box, crop_bgr)
# --------------------------------------------------------
def detect_faces_in_frame(
    frame_bgr: np.ndarray,
    margin: float = MARGIN,
    min_confidence: float = MIN_CONFIDENCE,
) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Detect every confident face in the frame.

    Returns a list of (box, crop_bgr) where box = (x1,y1,x2,y2) already
    expanded with margin, squared, and clipped to the frame — exactly the
    same geometry crop.py used for training, so the model sees familiar crops.
    """
    faces = RetinaFace.detect_faces(frame_bgr)
    if not isinstance(faces, dict) or len(faces) == 0:
        return []

    H, W = frame_bgr.shape[:2]
    results = []
    for key, info in faces.items():
        if info["score"] < min_confidence:
            continue
        x1, y1, x2, y2 = info["facial_area"]

        # margin (same as crop.py)
        w, h = x2 - x1, y2 - y1
        x1 -= int(w * margin / 2);  y1 -= int(h * margin / 2)
        x2 += int(w * margin / 2);  y2 += int(h * margin / 2)

        # square (same as crop.py)
        x1, y1, x2, y2 = make_square(x1, y1, x2, y2)

        # clip to frame bounds
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(W, x2);  y2 = min(H, y2)

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        results.append(((x1, y1, x2, y2), crop))
    return results


# --------------------------------------------------------
# Inference
# --------------------------------------------------------
@torch.no_grad()
def predict_smile(
    model: nn.Module,
    crop_bgr: np.ndarray,
    transform: transforms.Compose,
    device: torch.device,
) -> float:
    """Return P(smile) in [0, 1] for a single BGR face crop."""
    # training used RGB (PIL), so convert BGR -> RGB -> PIL
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)   # [1, 3, 128, 128]
    logit = model(tensor).item()
    prob = 1.0 / (1.0 + np.exp(-logit))                   # sigmoid
    return float(prob)


# --------------------------------------------------------
# Drawing
# --------------------------------------------------------
def draw_face_result(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    prob: float,
    threshold: float = SMILE_THRESHOLD,
) -> None:
    """Draw a coloured box + label on the frame (in-place)."""
    x1, y1, x2, y2 = box
    if prob >= threshold:
        color = COLOR_SMILE
        label = f"SMILE  {prob:.2f}"
    else:
        color = COLOR_NONSMILE
        label = f"NO SMILE  {prob:.2f}"

    # box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # label with background bar above the box
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_y = max(y1, th + 6)
    cv2.rectangle(frame, (x1, label_y - th - 6), (x1 + tw + 6, label_y), color, -1)
    cv2.putText(frame, label, (x1 + 3, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_info_bar(frame: np.ndarray, frame_idx: int, total: int, n_faces: int) -> None:
    """Small status line at the top-left."""
    info = f"Frame {frame_idx}/{total}  |  faces: {n_faces}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), COLOR_INFO_BG, -1)
    cv2.putText(frame, info, (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_INFO, 1, cv2.LINE_AA)


# --------------------------------------------------------
# Video file processing
# --------------------------------------------------------
def process_video_file(
    input_path: str,
    output_path: str,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    show: bool,
) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"ERROR: cannot open video: {input_path}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[video] input : {input_path}")
    print(f"[video] size  : {W}x{H}  fps={fps:.1f}  frames={total}")
    print(f"[video] output: {output_path}\n")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    frame_idx = 0
    total_faces = 0
    total_smiles = 0
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        faces = detect_faces_in_frame(frame)
        for box, crop in faces:
            prob = predict_smile(model, crop, transform, device)
            draw_face_result(frame, box, prob)
            total_faces += 1
            if prob >= SMILE_THRESHOLD:
                total_smiles += 1

        draw_info_bar(frame, frame_idx, total, len(faces))
        writer.write(frame)

        if show:
            cv2.imshow("smile detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[video] interrupted by user (q)")
                break

        if frame_idx % 10 == 0 or frame_idx == total:
            elapsed = time.time() - t_start
            eta = (elapsed / frame_idx) * (total - frame_idx) if frame_idx else 0
            print(f"[{frame_idx}/{total}]  faces={total_faces}  "
                  f"smiles={total_smiles}  elapsed={elapsed:.1f}s  eta={eta:.1f}s")

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(f"\n=== Done ===")
    print(f"frames processed : {frame_idx}")
    print(f"total faces      : {total_faces}")
    print(f"total smiles     : {total_smiles}  "
          f"({total_smiles/max(total_faces,1):.1%} of faces)")
    print(f"elapsed time     : {elapsed:.1f}s  "
          f"({frame_idx/max(elapsed,1e-6):.1f} fps)")
    print(f"output video     : {output_path}")


# --------------------------------------------------------
# Webcam processing (press q to quit)
# --------------------------------------------------------
def process_webcam(
    camera_index: int,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: cannot open webcam #{camera_index}")
        return
    print(f"[webcam] camera #{camera_index} opened. Press 'q' to quit.\n")

    frame_idx = 0
    total_faces = 0
    total_smiles = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[webcam] frame read failed")
            break
        frame_idx += 1

        faces = detect_faces_in_frame(frame)
        for box, crop in faces:
            prob = predict_smile(model, crop, transform, device)
            draw_face_result(frame, box, prob)
            total_faces += 1
            if prob >= SMILE_THRESHOLD:
                total_smiles += 1

        # live counter
        info = f"Frame {frame_idx} | faces {len(faces)} | smiles so far {total_smiles}"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), COLOR_INFO_BG, -1)
        cv2.putText(frame, info, (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_INFO, 1, cv2.LINE_AA)

        cv2.imshow("smile detection (webcam)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n=== Webcam session ended ===")
    print(f"frames : {frame_idx}  faces: {total_faces}  smiles: {total_smiles}")


# --------------------------------------------------------
# CLI
# --------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        print("[device] using CUDA")
        return torch.device("cuda")
    print("[device] using CPU")
    return torch.device("cpu")


def main():
    global SMILE_THRESHOLD
    p = argparse.ArgumentParser(description="Test smile classifier on video or webcam")
    p.add_argument("--input",     type=str, default=INPUT_VIDEO,
                   help="video file path, or a camera index like '0' for webcam")
    p.add_argument("--output",    type=str, default=OUTPUT_VIDEO,
                   help="output video path (ignored for webcam)")
    p.add_argument("--checkpoint", type=str, default=CHECKPOINT_PATH)
    p.add_argument("--show",      action="store_true",
                   help="display each frame live while processing")
    p.add_argument("--threshold", type=float, default=SMILE_THRESHOLD,
                   help="probability threshold for 'smile' label")
    args = p.parse_args()

    SMILE_THRESHOLD = args.threshold

    device = get_device()
    model = load_trained_model(args.checkpoint, device)
    transform = get_inference_transform(IMAGE_SIZE)

    # webcam if input is a plain integer
    if args.input.isdigit():
        process_webcam(int(args.input), model, transform, device)
    else:
        process_video_file(args.input, args.output, model, transform, device, args.show)


if __name__ == "__main__":
    main()
