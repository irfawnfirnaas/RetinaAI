from pathlib import Path
from typing import Dict, List, Tuple

import timm
import torch
import torch.nn as nn

DR_CLASS_MAPPING: Dict[int, str] = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

GRADCAM_TARGET_LAYER = "conv_head"


def build_efficientnet_b3(
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    """
    Build timm EfficientNet-B3 matching RetinaAI FastAPI backend architecture.

    The returned model preserves `conv_head` for Grad-CAM and `classifier`
    with `num_classes=5` outputs.
    """
    model = timm.create_model(
        "efficientnet_b3",
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


def verify_efficientnet_architecture(
    model: nn.Module,
    expected_num_classes: int = 5,
    expected_gradcam_layer: str = GRADCAM_TARGET_LAYER,
) -> None:
    """Verify classifier output count and presence of the Grad-CAM target layer."""
    named_modules = dict(model.named_modules())
    if expected_gradcam_layer not in named_modules:
        raise ValueError(
            f"Expected Grad-CAM layer '{expected_gradcam_layer}' not found in model."
        )

    classifier = getattr(model, "classifier", None)
    if classifier is None or getattr(classifier, "out_features", None) != expected_num_classes:
        raise ValueError(
            f"Expected classifier with {expected_num_classes} outputs, "
            f"found {getattr(classifier, 'out_features', None)}."
        )


def freeze_backbone(model: nn.Module) -> Tuple[int, int]:
    """
    Freeze all backbone parameters while keeping the classification head trainable.

    Returns:
        (trainable_params, total_params)
    """
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier.")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def verify_frozen_backbone(model: nn.Module) -> Tuple[int, int]:
    """Verify that ONLY classification head parameters are trainable."""
    non_head_trainable = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and not name.startswith("classifier.")
    ]
    head_trainable = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and name.startswith("classifier.")
    ]
    if non_head_trainable:
        raise AssertionError(
            f"Expected frozen backbone, but found trainable backbone params: {non_head_trainable[:5]}"
        )
    if not head_trainable:
        raise AssertionError("Expected trainable classifier parameters, found none.")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def unfreeze_partial_backbone(
    model: nn.Module,
    num_final_blocks: int = 2,
) -> Tuple[int, int]:
    """
    Unfreeze only the final `num_final_blocks` EfficientNet-B3 feature blocks,
    `conv_head`, `bn2`, and `classifier`, keeping earlier feature layers frozen.
    """
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    blocks = getattr(model, "blocks", None)
    total_blocks = len(blocks) if blocks is not None else 0
    start_block = max(0, total_blocks - max(1, num_final_blocks))
    unfrozen_prefixes = tuple(
        [f"blocks.{idx}." for idx in range(start_block, total_blocks)]
        + ["conv_head.", "bn2.", "classifier."]
    )

    for name, param in model.named_parameters():
        if name.startswith(unfrozen_prefixes):
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def unfreeze_all(model: nn.Module) -> Tuple[int, int]:
    """Unfreeze all parameters for full end-to-end fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def get_parameter_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> List[Dict[str, object]]:
    """Separate backbone and classifier head parameters for differential learning rates."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("classifier."):
            head_params.append(param)
        else:
            backbone_params.append(param)

    groups: List[Dict[str, object]] = []
    if backbone_params:
        groups.append(
            {
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            }
        )
    if head_params:
        groups.append(
            {
                "params": head_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
            }
        )
    return groups


def load_strict_state_dict(
    weights_path: Path,
    num_classes: int = 5,
    device: str = "cpu",
) -> nn.Module:
    """
    Load exported state_dict strictly using the exact backend architecture initialization:
    `timm.create_model("efficientnet_b3", pretrained=False, num_classes=5)`.
    """
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = build_efficientnet_b3(num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model
