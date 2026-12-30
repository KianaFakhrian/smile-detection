
import argparse
import os
import time
import copy
from typing import Tuple, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import get_dataloaders
from model import (
    build_model,
    freeze_backbone,
    unfreeze_backbone,
    count_trainable_parameters,
    count_total_parameters,
)


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

CROPPED_DIR = "cropped"
LABELS_FILE = "cropped_labels.txt"

IMAGE_SIZE = 128
BATCH_SIZE = 32

FREEZE_EPOCHS = 3
FINETUNE_EPOCHS = 6

FREEZE_LR = 5e-4
FINETUNE_LR = 2e-5

NUM_UNFROZEN = 2

WEIGHT_DECAY = 1e-4

EARLY_STOP_PATIENCE = 4
MIN_DELTA = 1e-4

CHECKPOINT_PATH = "smile_mobilenetv2_less_overfit.pth"
LOG_DIR = "logs_less_overfit"


# ============================================================
# DEVICE
# ============================================================

def get_device() -> torch.device:

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[device] using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[device] using CPU")

    return device


# ============================================================
# BATCH NORMALIZATION CONTROL
# ============================================================

def keep_frozen_batchnorm_eval(model):

    for module in model.features.modules():

        if isinstance(module, nn.modules.batchnorm._BatchNorm):

            if not any(p.requires_grad for p in module.parameters()):
                module.eval()


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device,
) -> Tuple[float, float]:

    model.train()

    # Keep BatchNorm layers of frozen blocks in evaluation mode
    keep_frozen_batchnorm_eval(model)

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().view(-1, 1)

        optimizer.zero_grad()

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = (torch.sigmoid(logits) >= 0.5).float().view(-1)

        correct += (preds == labels.view(-1)).sum().item()
        total += images.size(0)

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)

    return avg_loss, accuracy


# ============================================================
# VALIDATION / TEST
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion,
    device,
) -> Tuple[float, float]:

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().view(-1, 1)

        logits = model(images)

        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)

        preds = (torch.sigmoid(logits) >= 0.5).float().view(-1)

        correct += (preds == labels.view(-1)).sum().item()
        total += images.size(0)

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)

    return avg_loss, accuracy


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train(
    cropped_dir: str,
    labels_file: str,
    image_size: int,
    batch_size: int,
    freeze_epochs: int,
    finetune_epochs: int,
    freeze_lr: float,
    finetune_lr: float,
    num_unfrozen: int,
    checkpoint_path: str,
    num_workers: int,
    seed: int,
) -> Dict:

    # --------------------------------------------------------
    # Setup
    # --------------------------------------------------------

    device = get_device()

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    train_loader, val_loader, test_loader, split_info = get_dataloaders(
        cropped_dir=cropped_dir,
        labels_file=labels_file,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model(
        num_classes=1,
        pretrained=True
    ).to(device)

    total_p = count_total_parameters(model)
    trainable_p = count_trainable_parameters(model)

    print(f"[model] total params: {total_p:,}")
    print(f"[model] trainable params: {trainable_p:,}")

    criterion = nn.BCEWithLogitsLoss()

    # --------------------------------------------------------
    # Training history
    # --------------------------------------------------------

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = None

    # ========================================================
    # STAGE 1: FREEZE BACKBONE
    # ========================================================

    print("\n" + "=" * 60)
    print("STAGE 1: Training classifier head")
    print("=" * 60)

    freeze_backbone(model)

    optimizer1 = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=freeze_lr,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler1 = ReduceLROnPlateau(
        optimizer1,
        mode="min",
        factor=0.5,
        patience=1,
    )

    for epoch in range(1, freeze_epochs + 1):

        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer1,
            device,
        )

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        scheduler1.step(val_loss)

        elapsed = time.time() - start_time

        print(
            f"[freeze {epoch}/{freeze_epochs}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best model based on validation loss
        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_val_acc = val_acc

            best_state = copy.deepcopy(model.state_dict())

    # ========================================================
    # STAGE 2: FINE-TUNING
    # ========================================================

    print("\n" + "=" * 60)
    print(
        f"STAGE 2: Fine-tuning last {num_unfrozen} blocks"
    )
    print("=" * 60)

    newly_unfrozen = unfreeze_backbone(
        model,
        n_last_blocks=num_unfrozen,
    )

    trainable_p2 = count_trainable_parameters(model)

    print(f"[model] newly unfrozen params: {newly_unfrozen:,}")
    print(f"[model] trainable params now: {trainable_p2:,}")

    optimizer2 = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=finetune_lr,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler2 = ReduceLROnPlateau(
        optimizer2,
        mode="min",
        factor=0.5,
        patience=1,
    )

    early_stop_counter = 0

    for epoch in range(1, finetune_epochs + 1):

        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer2,
            device,
        )

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        scheduler2.step(val_loss)

        elapsed = time.time() - start_time

        print(
            f"[finetune {epoch}/{finetune_epochs}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Check whether validation loss improved
        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_val_acc = val_acc

            best_state = copy.deepcopy(model.state_dict())

            early_stop_counter = 0

        else:

            early_stop_counter += 1

        # Early stopping
        if early_stop_counter >= EARLY_STOP_PATIENCE:

            print(
                "\n[early stopping] "
                "Validation loss did not improve."
            )

            break

    # ========================================================
    # SAVE BEST CHECKPOINT
    # ========================================================

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    os.makedirs(
        os.path.dirname(checkpoint_path) or ".",
        exist_ok=True,
    )

    checkpoint = {
        "model_state_dict": best_state,
        "architecture": "mobilenet_v2",
        "num_classes": 1,
        "image_size": image_size,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "history": history,
        "split_info": split_info,
    }

    torch.save(checkpoint, checkpoint_path)

    print("\n" + "=" * 60)
    print("[save] Best model saved successfully")
    print(f"[save] checkpoint: {checkpoint_path}")
    print(f"[save] best val loss: {best_val_loss:.4f}")
    print(f"[save] best val accuracy: {best_val_acc:.4f}")
    print("=" * 60)

    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    model.load_state_dict(best_state)

    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    print("\n[TEST RESULTS]")
    print(f"test_loss = {test_loss:.4f}")
    print(f"test_acc  = {test_acc:.4f}")

    # ========================================================
    # SAVE TRAINING CURVES
    # ========================================================

    os.makedirs(LOG_DIR, exist_ok=True)

    plot_path = os.path.join(
        LOG_DIR,
        "training_curves.png",
    )

    _plot_curves(
        history,
        freeze_epochs,
        plot_path,
    )

    return {
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "history": history,
        "split_info": split_info,
    }


# ============================================================
# PLOT TRAINING CURVES
# ============================================================

def _plot_curves(
    history: Dict,
    freeze_epochs: int,
    out_path: str,
) -> None:

    try:
        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

    except Exception:

        print("[plot] matplotlib unavailable.")
        return

    epochs = range(
        1,
        len(history["train_loss"]) + 1,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
        constrained_layout=True,
    )

    # Loss
    axes[0].plot(
        epochs,
        history["train_loss"],
        "-o",
        label="train",
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        "-s",
        label="validation",
    )

    axes[0].axvline(
        freeze_epochs + 0.5,
        color="gray",
        linestyle="--",
        alpha=0.6,
        label="fine-tune start",
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Accuracy
    axes[1].plot(
        epochs,
        history["train_acc"],
        "-o",
        label="train",
    )

    axes[1].plot(
        epochs,
        history["val_acc"],
        "-s",
        label="validation",
    )

    axes[1].axvline(
        freeze_epochs + 0.5,
        color="gray",
        linestyle="--",
        alpha=0.6,
        label="fine-tune start",
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.suptitle(
        "Smile Detection - MobileNetV2",
        fontsize=13,
    )

    fig.savefig(
        out_path,
        dpi=110,
    )

    plt.close(fig)

    print(f"[plot] training curves saved: {out_path}")


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 Smile Classifier"
    )

    parser.add_argument(
        "--cropped_dir",
        type=str,
        default=CROPPED_DIR,
    )

    parser.add_argument(
        "--labels_file",
        type=str,
        default=LABELS_FILE,
    )

    parser.add_argument(
        "--image_size",
        type=int,
        default=IMAGE_SIZE,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--freeze_epochs",
        type=int,
        default=FREEZE_EPOCHS,
    )

    parser.add_argument(
        "--finetune_epochs",
        type=int,
        default=FINETUNE_EPOCHS,
    )

    parser.add_argument(
        "--freeze_lr",
        type=float,
        default=FREEZE_LR,
    )

    parser.add_argument(
        "--finetune_lr",
        type=float,
        default=FINETUNE_LR,
    )

    parser.add_argument(
        "--num_unfrozen",
        type=int,
        default=NUM_UNFROZEN,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=CHECKPOINT_PATH,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    result = train(
        cropped_dir=args.cropped_dir,
        labels_file=args.labels_file,
        image_size=args.image_size,
        batch_size=args.batch_size,
        freeze_epochs=args.freeze_epochs,
        finetune_epochs=args.finetune_epochs,
        freeze_lr=args.freeze_lr,
        finetune_lr=args.finetune_lr,
        num_unfrozen=args.num_unfrozen,
        checkpoint_path=args.checkpoint,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    print("\n========== FINAL SUMMARY ==========")

    print(f"Best validation accuracy: {result['best_val_acc']:.4f}")
    print(f"Best validation loss: {result['best_val_loss']:.4f}")
    print(f"Test accuracy: {result['test_acc']:.4f}")
    print(f"Test loss: {result['test_loss']:.4f}")

    print(f"Checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
