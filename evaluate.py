"""
evaluate.py — Evaluate a trained smile-detection checkpoint on the test set.

Loads the best checkpoint saved by train.py and reports:
  - overall accuracy
  - precision / recall / F1 (per class + macro)
  - confusion matrix (saved as PNG)
  - ROC curve + AUC (saved as PNG)
  - a small gallery of correct + misclassified samples (saved as PNG)

Usage:
  python evaluate.py
  python evaluate.py --checkpoint smile_mobilenetv2_best.pth
"""

import argparse
import os
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn

from dataset import get_dataloaders, get_transforms, load_labels
from model import build_model


CHECKPOINT_PATH = "smile_mobilenetv2_best.pth"
CROPPED_DIR     = "cropped"
LABELS_FILE     = "cropped_labels.txt"
IMAGE_SIZE      = 128
EVAL_DIR        = "eval_results"
CLASS_NAMES     = ["non-smile", "smile"]


# ============================================================
# Device
# ============================================================
def get_device() -> torch.device:
    if torch.cuda.is_available():
        print(f"[device] CUDA: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("[device] CPU")
    return torch.device("cpu")


# ============================================================
# Collect predictions on the test loader
# ============================================================
@torch.no_grad()
def collect_predictions(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (probs, preds, labels) as 1-D numpy arrays."""
    model.eval()
    probs_list, labels_list = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).view(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(labels.numpy())
    probs  = np.concatenate(probs_list)
    labels = np.concatenate(labels_list)
    preds  = (probs >= 0.5).astype(int)
    return probs, preds, labels


# ============================================================
# Metrics
# ============================================================
def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    """Binary classification metrics computed from scratch (no sklearn needed)."""
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision_smile = tp / max(tp + fp, 1)
    recall_smile    = tp / max(tp + fn, 1)
    f1_smile        = 2 * precision_smile * recall_smile / max(precision_smile + recall_smile, 1e-12)

    precision_non = tn / max(tn + fn, 1)
    recall_non    = tn / max(tn + fp, 1)
    f1_non        = 2 * precision_non * recall_non / max(precision_non + recall_non, 1e-12)

    macro_f1 = (f1_smile + f1_non) / 2
    return {
        "accuracy": accuracy,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision_smile": precision_smile,
        "recall_smile": recall_smile,
        "f1_smile": f1_smile,
        "precision_non": precision_non,
        "recall_non": recall_non,
        "f1_non": f1_non,
        "macro_f1": macro_f1,
    }


def print_metrics(m: dict) -> None:
    print("\n" + "=" * 50)
    print("TEST SET METRICS")
    print("=" * 50)
    print(f"  Accuracy          : {m['accuracy']:.4f}")
    print(f"  Macro F1          : {m['macro_f1']:.4f}")
    print()
    print(f"  Class 'smile'    (1):")
    print(f"     precision={m['precision_smile']:.4f}  recall={m['recall_smile']:.4f}  f1={m['f1_smile']:.4f}")
    print(f"  Class 'non-smile'(0):")
    print(f"     precision={m['precision_non']:.4f}  recall={m['recall_non']:.4f}  f1={m['f1_non']:.4f}")
    print()
    print("  Confusion matrix (rows=true, cols=pred):")
    print(f"               pred=non-smile  pred=smile")
    print(f"   true=non-smile   {m['tn']:<14}  {m['fp']:<10}")
    print(f"   true=smile       {m['fn']:<14}  {m['tp']:<10}")


# ============================================================
# Plots (matplotlib, lazy import)
# ============================================================
def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    for fp in [
        "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_confusion_matrix(cm: np.ndarray, out_path: str) -> None:
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion Matrix")
    # annotate each cell
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"[plot] confusion matrix -> {out_path}")


def plot_roc(probs: np.ndarray, labels: np.ndarray, out_path: str) -> float:
    plt = _setup_matplotlib()
    # ROC: sort by prob desc, sweep threshold
    order = np.argsort(-probs)
    p_sorted = probs[order]
    y_sorted = labels[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    P = max(int((labels == 1).sum()), 1)
    N = max(int((labels == 0).sum()), 1)
    tpr = tp / P
    fpr = fp / N
    # prepend (0,0)
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    # AUC via trapezoid
    auc = float(np.trapezoid(tpr, fpr))

    fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"[plot] ROC curve        -> {out_path}  (AUC={auc:.4f})")
    return auc


def plot_sample_gallery(
    model, loader, device, probs, preds, labels, out_path: str, n: int = 8
) -> None:
    """Show n correct + n wrong predictions (uses the raw images from one batch)."""
    plt = _setup_matplotlib()
    # grab one batch for visualization
    images_batch, labels_batch= next(iter(loader))
    with torch.no_grad():
        logits = model(images_batch.to(device)).view(-1).cpu().numpy()
    b_probs = 1 / (1 + np.exp(-logits))   # sigmoid
    b_preds = (b_probs >= 0.5).astype(int)
    b_labels = labels_batch.numpy()

    correct_idx = np.where(b_preds == b_labels)[0]
    wrong_idx   = np.where(b_preds != b_labels)[0]

    # denormalize for display (ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std  = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    imgs = images_batch.numpy() * std + mean
    imgs = np.clip(imgs, 0, 1)

    n_show = min(n, len(correct_idx), len(wrong_idx))
    if n_show == 0:
        print("[plot] no room for gallery, skipping")
        return
    fig, axes = plt.subplots(2, n_show, figsize=(2.2 * n_show, 5), constrained_layout=True)
    if n_show == 1:
        axes = axes.reshape(2, 1)
    for k in range(n_show):
        # correct row
        ci = correct_idx[k]
        axes[0, k].imshow(imgs[ci].transpose(1, 2, 0))
        axes[0, k].set_title(f"✓ p={b_probs[ci]:.2f}\ntrue={CLASS_NAMES[b_labels[ci]]}",
                             fontsize=9, color="green")
        axes[0, k].axis("off")
        # wrong row
        if len(wrong_idx) > k:
            wi = wrong_idx[k]
            axes[1, k].imshow(imgs[wi].transpose(1, 2, 0))
            axes[1, k].set_title(
                f"✗ p={b_probs[wi]:.2f}\ntrue={CLASS_NAMES[b_labels[wi]]} pred={CLASS_NAMES[b_preds[wi]]}",
                fontsize=9, color="red")
            axes[1, k].axis("off")
        else:
            axes[1, k].axis("off")
    axes[0, 0].set_ylabel("correct", fontsize=10)
    axes[1, 0].set_ylabel("wrong", fontsize=10)
    fig.suptitle("Sample predictions (correct vs wrong)", fontsize=12)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"[plot] sample gallery   -> {out_path}")


# ============================================================
# Main
# ============================================================
def main():
    p = argparse.ArgumentParser(description="Evaluate trained smile classifier")
    p.add_argument("--checkpoint",  type=str, default=CHECKPOINT_PATH)
    p.add_argument("--cropped_dir", type=str, default=CROPPED_DIR)
    p.add_argument("--labels_file", type=str, default=LABELS_FILE)
    p.add_argument("--image_size",  type=int, default=IMAGE_SIZE)
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed",        type=int, default=42)
    args = p.parse_args()

    device = get_device()

    # rebuild dataloaders with the SAME seed so test split matches training
    _, _, test_loader, split_info = get_dataloaders(
        cropped_dir=args.cropped_dir,
        labels_file=args.labels_file,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"[eval] test set size: {split_info['test']}")

    # build model and load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model(num_classes=checkpoint.get("num_classes", 1), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    print(f"[eval] loaded checkpoint: {args.checkpoint}  "
          f"(best_val_acc={checkpoint.get('best_val_acc', float('nan')):.4f})")

    # collect predictions
    probs, preds, labels = collect_predictions(model, test_loader, device)

    # metrics
    m = compute_metrics(preds, labels)
    print_metrics(m)

    # plots
    os.makedirs(EVAL_DIR, exist_ok=True)
    cm = np.array([[m["tn"], m["fp"]],
                   [m["fn"], m["tp"]]])
    plot_confusion_matrix(cm, os.path.join(EVAL_DIR, "confusion_matrix.png"))
    auc = plot_roc(probs, labels, os.path.join(EVAL_DIR, "roc_curve.png"))
    try:
        plot_sample_gallery(model, test_loader, device, probs, preds, labels,
                            os.path.join(EVAL_DIR, "sample_gallery.png"))
    except Exception as e:
        print(f"[plot] gallery skipped: {e}")

    # save a small text report
    report_path = os.path.join(EVAL_DIR, "report.txt")
    with open(report_path, "w") as f:
        f.write("Smile Detection — Test Set Evaluation\n")
        f.write("=" * 40 + "\n")
        f.write(f"checkpoint : {args.checkpoint}\n")
        f.write(f"test size  : {split_info['test']}\n")
        f.write(f"accuracy   : {m['accuracy']:.4f}\n")
        f.write(f"macro F1   : {m['macro_f1']:.4f}\n")
        f.write(f"AUC        : {auc:.4f}\n")
        f.write(f"smile  : P={m['precision_smile']:.4f} R={m['recall_smile']:.4f} F1={m['f1_smile']:.4f}\n")
        f.write(f"non-sm : P={m['precision_non']:.4f} R={m['recall_non']:.4f} F1={m['f1_non']:.4f}\n")
        f.write(f"confusion (tn,fp,fn,tp) = ({m['tn']},{m['fp']},{m['fn']},{m['tp']})\n")
    print(f"\n[eval] report -> {report_path}")


if __name__ == "__main__":
    main()
