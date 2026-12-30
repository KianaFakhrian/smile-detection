"""
model.py — MobileNetV2 backbone (ImageNet pre-trained) + fresh binary head.

Transfer-learning setup:
  - Backbone: MobileNetV2 with ImageNet weights (frozen by default)
  - Head    : GlobalAvgPool -> Dropout -> Dense(128, relu) -> Dropout -> Dense(1, sigmoid)
  - Input   : 128x128x3 (matches crop.py output)
  - Output  : single probability (smile = 1)

Functions:
  build_model(num_classes=1)              -> nn.Module  (frozen backbone)
  freeze_backbone(model)                  -> None
  unfreeze_backbone(model, n_last=4)      -> None  (for fine-tuning stage)
  count_trainable_parameters(model)       -> int
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int = 1, pretrained: bool = True) -> nn.Module:
    """Build a MobileNetV2-based binary smile classifier.

    The backbone is loaded with ImageNet weights and immediately frozen;
    only the fresh classification head is trainable. Call unfreeze_backbone()
    later to start the fine-tuning stage.
    """
    if pretrained:
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    else:
        weights = None
    model = models.mobilenet_v2(weights=weights)

    # --- replace the classifier head ---
    # MobileNetV2's classifier is:
    #   Sequential(
    #     Dropout(0.2),
    #     Linear(last_channel=1280, 1000)   <- ImageNet 1000-way
    #   )
    in_features = model.classifier[-1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(128, num_classes),   # 1 logit for binary (use BCEWithLogitsLoss)
    )

    # freeze the feature backbone, keep only the head trainable
    freeze_backbone(model)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters of the MobileNetV2 feature extractor."""
    for name, param in model.named_parameters():
        # the classifier head parameters stay trainable
        if name.startswith("classifier"):
            param.requires_grad = True
        else:
            param.requires_grad = False


def unfreeze_backbone(model: nn.Module, n_last_blocks: int = 4) -> int:
    """Unfreeze the last `n_last_blocks` inverted-residual blocks of the backbone
    for the fine-tuning stage. Returns how many parameters became trainable.

    MobileNetV2 features is a Sequential of ~19 blocks. The last few capture
    high-level semantics (face parts, expressions) and benefit most from tuning.
    """
    features = model.features  # nn.Sequential of InvertedResidual blocks
    n_blocks = len(features)
    start = max(0, n_blocks - n_last_blocks)
    unfrozen = 0
    for i in range(start, n_blocks):
        for param in features[i].parameters():
            param.requires_grad = True
            unfrozen += param.numel()
    return unfrozen


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # quick self-test
    model = build_model(num_classes=1, pretrained=False)  # offline-safe
    total     = count_total_parameters(model)
    trainable = count_trainable_parameters(model)
    print(f"Total parameters     : {total:,}")
    print(f"Trainable (frozen bb): {trainable:,}  ({trainable/total:.2%})")

    # test a forward pass
    dummy = torch.randn(4, 3, 128, 128)
    out = model(dummy)
    print(f"Output shape: {out.shape}  (expected [4, 1])")

    print("\n-- after unfreeze_backbone(n_last_blocks=4) --")
    unfrozen = unfreeze_backbone(model, n_last_blocks=4)
    trainable = count_trainable_parameters(model)
    print(f"Newly unfrozen params: {unfrozen:,}")
    print(f"Trainable now        : {trainable:,}  ({trainable/total:.2%})")
