"""
Workflow:
  1. Lists images in ./images (sorted) and reads labels.txt
  2. labels.txt format (GENKI-4K, NO filenames):
        smile yaw pitch roll     <- one line per image
     Line N corresponds to the Nth image in sorted order.
  3. For each image, detects the most confident face with RetinaFace
  4. Adds a margin, makes the box square, clips to image bounds
  5. Resizes to TARGET_SIZE x TARGET_SIZE and saves to ./cropped/
  6. Writes cropped_labels.txt WITH filenames (self-describing):
        filename smile yaw pitch roll

Usage:
  pip install retina-face opencv-python numpy
  python crop.py
"""

import os
import cv2
import numpy as np
from retinaface import RetinaFace

# ======================== CONFIG ========================
INPUT_DIR        = "images"             # folder containing original GENKI JPGs
LABELS_FILE      = "labels.txt"         # GENKI-4K labels (smile yaw pitch roll per line)
OUTPUT_DIR       = "cropped"            # where cropped faces are saved
OUTPUT_LABELS    = "cropped_labels.txt" # labels file for the cropped set (with filenames)
TARGET_SIZE      = 128                  # output face size (128x128)
MARGIN           = 0.30                 # 30% padding around the face box
MIN_CONFIDENCE   = 0.90                 # ignore detections below this score
# ========================================================


def parse_labels(path):
    """Parse GENKI-4K labels.txt.

    Each line:  smile yaw pitch roll
    Line N corresponds to the Nth image (sorted alphabetically).
    Returns a list of {"smile": int, "pose": (yaw, pitch, roll) | None} in order.
    """
    labels = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            smile = int(parts[0])
            pose  = tuple(float(x) for x in parts[1:4]) if len(parts) >= 4 else None
            labels.append({"smile": smile, "pose": pose})
    return labels


def make_square(x1, y1, x2, y2):
    """Expand a bounding box to a square centred on the face."""
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = side / 2
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def crop_face(img_bgr, margin=MARGIN, min_confidence=MIN_CONFIDENCE):
    """Detect the most confident face and return a cropped BGR image (or None).

    RetinaFace.detect_faces returns:
      {"face_1": {"score": float, "facial_area": [x1, y1, x2, y2], "landmarks": {...}}}
    facial_area is [x1, y1, x2, y2] (top-left, bottom-right).
    """
    # RetinaFace accepts a BGR numpy array (it converts to RGB internally)
    faces = RetinaFace.detect_faces(img_bgr)

    if not isinstance(faces, dict) or len(faces) == 0:
        return None

    # pick the most confident detection
    best = max(faces.values(), key=lambda f: f["score"])
    if best["score"] < min_confidence:
        return None

    x1, y1, x2, y2 = best["facial_area"]
    H, W = img_bgr.shape[:2]

    # add margin around the box
    w, h = x2 - x1, y2 - y1
    x1 -= int(w * margin / 2);  y1 -= int(h * margin / 2)
    x2 += int(w * margin / 2);  y2 += int(h * margin / 2)

    # make it square (CNNs like square inputs)
    x1, y1, x2, y2 = make_square(x1, y1, x2, y2)

    # clip to image bounds
    x1 = max(0, x1);  y1 = max(0, y1)
    x2 = min(W, x2);  y2 = min(H, y2)

    return img_bgr[y1:y2, x1:x2]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 1. list images, sorted (line N of labels <-> Nth sorted image) ---
    if not os.path.isdir(INPUT_DIR):
        print(f"ERROR: input folder '{INPUT_DIR}' not found")
        return
    images = sorted(f for f in os.listdir(INPUT_DIR)
                    if f.lower().endswith((".jpg", ".jpeg", ".png")))

    # --- 2. read labels (positional, no filenames) ---
    labels = None
    if os.path.exists(LABELS_FILE):
        labels = parse_labels(LABELS_FILE)
        if len(labels) != len(images):
            print(f"WARNING: {len(images)} images but {len(labels)} label lines "
                  f"- counts differ! Pairing by position (first N).")
    else:
        print(f"NOTE: '{LABELS_FILE}' not found - processing images without labels.")

    total = len(images)
    processed = failed = 0
    out_f = open(OUTPUT_LABELS, "w") if labels else None

    print(f"First image : {images[0]}")
    print(f"Last  image : {images[-1]}")
    print(f"Total images: {total}\n")

    for i, fname in enumerate(images, 1):
        # label for this image is labels[i-1] (positional match)
        info = labels[i - 1] if labels and (i - 1) < len(labels) else None

        img_path = os.path.join(INPUT_DIR, fname)
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[{i}/{total}] CANNOT READ: {fname}")
            failed += 1
            continue

        face = crop_face(img_bgr)
        if face is None or face.size == 0:
            print(f"[{i}/{total}] NO FACE: {fname}")
            failed += 1
            continue

        face = cv2.resize(face, (TARGET_SIZE, TARGET_SIZE))
        cv2.imwrite(os.path.join(OUTPUT_DIR, fname), face)

        # write output label WITH filename (self-describing)
        if out_f and info:
            pose = info["pose"]
            if pose:
                out_f.write(f"{fname} {info['smile']} {pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f}\n")
            else:
                out_f.write(f"{fname} {info['smile']}\n")

        processed += 1
        if i % 100 == 0:
            print(f"[{i}/{total}]  processed={processed}  failed={failed}")

    if out_f:
        out_f.close()

    print(f"\n=== Done ===")
    print(f"Total={total}  Processed={processed}  Failed={failed}")
    print(f"Cropped faces : {OUTPUT_DIR}/")
    if labels:
        print(f"New labels    : {OUTPUT_LABELS}  (format: filename smile yaw pitch roll)")


if __name__ == "__main__":
    main() 