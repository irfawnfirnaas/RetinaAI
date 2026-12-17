"""
Pretrained-encoder U-Net architecture for 4-class retinal lesion segmentation.

Note on backend compatibility:
- Matches RetinaAI's 4 lesion channels in exact order:
  0: microaneurysms
  1: hemorrhages
  2: hard_exudates
  3: soft_exudates
- Uses 512x512 RGB ImageNet-normalized inputs and outputs raw logits of shape
  (B, 4, H, W) intended for multi-label sigmoid activation (because IDRiD lesion
  masks overlap across classes).
- Existing `backend/app/models/unet.py` currently holds a scratch `UNetArchitecture`;
  before loading these weights in FastAPI later, update backend model loading or
  wire `ml/inference/segmentation_inference.py` cleanly.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

LESION_CLASS_CHANNELS: Tuple[str, ...] = (
    "microaneurysms",
    "hemorrhages",
    "hard_exudates",
    "soft_exudates",
)

LESION_DISPLAY_NAMES: Dict[str, str] = {
    "microaneurysms": "Microaneurysms",
    "hemorrhages": "Hemorrhages",
    "hard_exudates": "Hard Exudates",
    "soft_exudates": "Soft Exudates",
}

# Exact RGBA colors matching backend/app/services/visualization_service.py and frontend tokens
LESION_RGBA_COLORS: Dict[str, Tuple[int, int, int, int]] = {
    "microaneurysms": (239, 68, 68, 190),   # Red (#EF4444)
    "hemorrhages": (249, 115, 22, 190),     # Orange (#F97316)
    "hard_exudates": (234, 179, 8, 190),    # Yellow (#EAB308)
    "soft_exudates": (6, 182, 212, 190),    # Cyan (#06B6D4)
}


class ConvBnRelu(nn.Module):
    """3x3 Conv -> BatchNorm -> ReLU building block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetDecoderBlock(nn.Module):
    """Bilinear upsampling + optional skip connection + two Conv-BN-ReLU layers."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.conv1 = ConvBnRelu(in_channels + skip_channels, out_channels)
        self.conv2 = ConvBnRelu(out_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.conv1(x)
        return self.conv2(x)


class PretrainedEncoderUNet(nn.Module):
    """
    Reproducible U-Net with a torchvision ResNet pretrained encoder.

    Supported encoders:
    - "resnet34" (recommended default: skip channels [64, 64, 128, 256, 512])
    - "resnet50" (deeper option: skip channels [64, 256, 512, 1024, 2048])
    """

    def __init__(
        self,
        encoder_name: str = "resnet34",
        pretrained: bool = True,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        normalized_name = (encoder_name or "resnet34").strip().lower()
        if normalized_name not in {"resnet34", "resnet50"}:
            raise ValueError(
                f"Unsupported encoder '{encoder_name}'. Choose 'resnet34' or 'resnet50'."
            )

        self.encoder_name = normalized_name
        self.num_classes = num_classes

        if normalized_name == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet34(weights=weights)
            enc_channels = (64, 64, 128, 256, 512)
        else:
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = models.resnet50(weights=weights)
            enc_channels = (64, 256, 512, 1024, 2048)

        # Split encoder into explicit multi-scale stages
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # stride 2
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # stride 4
        self.layer2 = backbone.layer2  # stride 8
        self.layer3 = backbone.layer3  # stride 16
        self.layer4 = backbone.layer4  # stride 32

        c0, c1, c2, c3, c4 = enc_channels
        self.decoder4 = UNetDecoderBlock(c4, c3, 256)
        self.decoder3 = UNetDecoderBlock(256, c2, 128)
        self.decoder2 = UNetDecoderBlock(128, c1, 64)
        self.decoder1 = UNetDecoderBlock(64, c0, 32)
        self.decoder0 = UNetDecoderBlock(32, 0, 16)

        self.segmentation_head = nn.Conv2d(16, num_classes, kernel_size=1)

    def encoder_modules(self) -> List[nn.Module]:
        return [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]

    def decoder_modules(self) -> List[nn.Module]:
        return [
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.decoder0,
            self.segmentation_head,
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]

        x0 = self.stem(x)              # 1/2
        x1 = self.layer1(self.maxpool(x0))  # 1/4
        x2 = self.layer2(x1)           # 1/8
        x3 = self.layer3(x2)           # 1/16
        x4 = self.layer4(x3)           # 1/32

        d4 = self.decoder4(x4, x3)     # 1/16
        d3 = self.decoder3(d4, x2)     # 1/8
        d2 = self.decoder2(d3, x1)     # 1/4
        d1 = self.decoder1(d2, x0)     # 1/2
        d0 = self.decoder0(d1, None)   # full resolution

        if d0.shape[-2:] != input_hw:
            d0 = F.interpolate(d0, size=input_hw, mode="bilinear", align_corners=False)

        return self.segmentation_head(d0)


def build_pretrained_unet(
    encoder_name: str = "resnet34",
    pretrained: bool = True,
    num_classes: int = 4,
) -> PretrainedEncoderUNet:
    """Construct the pretrained-encoder U-Net model."""
    return PretrainedEncoderUNet(
        encoder_name=encoder_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )


def verify_unet_architecture(
    model: nn.Module,
    num_classes: int = 4,
) -> Dict[str, Any]:
    """Verify segmentation head output channels and encoder/decoder parameter counts."""
    head = getattr(model, "segmentation_head", None)
    if head is None or getattr(head, "out_channels", None) != num_classes:
        raise ValueError(
            f"Expected segmentation_head with {num_classes} output channels, got {head}."
        )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "encoder_name": getattr(model, "encoder_name", "unknown"),
        "num_classes": num_classes,
        "lesion_channels": list(LESION_CLASS_CHANNELS),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


def freeze_encoder(model: PretrainedEncoderUNet) -> Tuple[int, int]:
    """Freeze pretrained encoder weights and keep decoder + segmentation head trainable."""
    for mod in model.encoder_modules():
        for param in mod.parameters():
            param.requires_grad = False
    for mod in model.decoder_modules():
        for param in mod.parameters():
            param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def verify_frozen_encoder(model: PretrainedEncoderUNet) -> Tuple[int, int]:
    """Assert that every encoder parameter is frozen and decoder/head parameters are trainable."""
    encoder_prefixes = ("stem.", "layer1.", "layer2.", "layer3.", "layer4.")
    leaked = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and name.startswith(encoder_prefixes)
    ]
    if leaked:
        raise AssertionError(
            f"Expected encoder parameters to be frozen, found trainable: {leaked[:5]}"
        )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if trainable == 0:
        raise AssertionError("No trainable decoder parameters found.")
    return trainable, total


def unfreeze_all_unet(model: PretrainedEncoderUNet) -> Tuple[int, int]:
    """Unfreeze all encoder and decoder parameters for joint fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def get_unet_parameter_groups(
    model: PretrainedEncoderUNet,
    encoder_lr: float,
    decoder_lr: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Build differential optimizer parameter groups for pretrained encoder vs U-Net decoder."""
    encoder_params = [
        p
        for mod in model.encoder_modules()
        for p in mod.parameters()
        if p.requires_grad
    ]
    decoder_params = [
        p
        for mod in model.decoder_modules()
        for p in mod.parameters()
        if p.requires_grad
    ]
    groups: List[Dict[str, Any]] = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": encoder_lr, "weight_decay": weight_decay})
    if decoder_params:
        groups.append({"params": decoder_params, "lr": decoder_lr, "weight_decay": weight_decay})
    return groups


def extract_unet_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Unsupported checkpoint format: cannot extract state_dict.")


def load_strict_unet_state_dict(
    model: PretrainedEncoderUNet,
    weights_path: Path,
    device: str | torch.device = "cpu",
) -> PretrainedEncoderUNet:
    """Strictly load exported U-Net state_dict into PretrainedEncoderUNet."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Segmentation weights not found: {weights_path}")
    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = extract_unet_state_dict(ckpt)
    cleaned = {
        k.removeprefix("module."): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    return model
