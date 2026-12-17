import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from app.models.efficientnet import extract_state_dict

LESION_CLASS_CHANNELS: tuple[str, ...] = (
    "microaneurysms",
    "hemorrhages",
    "hard_exudates",
    "soft_exudates",
)


class DoubleConv(nn.Module):
    """Standard U-Net (Conv2d -> BatchNorm -> ReLU) x 2 block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UNetArchitecture(nn.Module):
    """Legacy scratch 2D U-Net retained for backward compatibility with scratch checkpoints."""

    def __init__(self, in_channels: int = 3, out_channels: int = 4) -> None:
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))

        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(128, 64)

        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self._cat_and_conv(self.up1(x5), x4, self.conv1)
        x = self._cat_and_conv(self.up2(x), x3, self.conv2)
        x = self._cat_and_conv(self.up3(x), x2, self.conv3)
        x = self._cat_and_conv(self.up4(x), x1, self.conv4)
        return self.outc(x)

    @staticmethod
    def _cat_and_conv(
        upsampled: torch.Tensor, skip: torch.Tensor, conv: nn.Module
    ) -> torch.Tensor:
        diff_y = skip.size(2) - upsampled.size(2)
        diff_x = skip.size(3) - upsampled.size(3)
        if diff_x != 0 or diff_y != 0:
            upsampled = F.pad(
                upsampled,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        return conv(torch.cat([skip, upsampled], dim=1))


class ConvBnRelu(nn.Module):
    """3x3 Conv -> BatchNorm -> ReLU building block matching ml/architectures/unet.py."""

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
    """Bilinear upsampling + skip concatenation + two Conv-BN-ReLU layers."""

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
    """ResNet34/ResNet50 U-Net architecture matching ml/architectures/unet.py."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        normalized_name = (encoder_name or "resnet34").strip().lower()
        if normalized_name == "resnet50":
            backbone = tv_models.resnet50(weights=None)
            enc_channels = (64, 256, 512, 1024, 2048)
        else:
            normalized_name = "resnet34"
            backbone = tv_models.resnet34(weights=None)
            enc_channels = (64, 64, 128, 256, 512)

        self.encoder_name = normalized_name
        self.num_classes = num_classes

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        c0, c1, c2, c3, c4 = enc_channels
        self.decoder4 = UNetDecoderBlock(c4, c3, 256)
        self.decoder3 = UNetDecoderBlock(256, c2, 128)
        self.decoder2 = UNetDecoderBlock(128, c1, 64)
        self.decoder1 = UNetDecoderBlock(64, c0, 32)
        self.decoder0 = UNetDecoderBlock(32, 0, 16)
        self.segmentation_head = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]
        x0 = self.stem(x)
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        d4 = self.decoder4(x4, x3)
        d3 = self.decoder3(d4, x2)
        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)
        d0 = self.decoder0(d1, None)

        if d0.shape[-2:] != input_hw:
            d0 = F.interpolate(d0, size=input_hw, mode="bilinear", align_corners=False)
        return self.segmentation_head(d0)


class UNetLesionSegmentor:
    """Loads PretrainedEncoderUNet (or legacy UNetArchitecture) weights for lesion masks."""

    def __init__(self, num_classes: int = 4, device: str = "cpu") -> None:
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.model: nn.Module | None = None
        self.arch_name: str = "unknown"
        self.default_threshold: float = 0.5
        self.input_size: tuple[int, int] = (512, 512)
        self.model_version: Optional[str] = None
        self.loaded: bool = False

    def load_weights(self, weights_path: Path) -> None:
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        state_dict = extract_state_dict(checkpoint)

        is_pretrained_unet = any(
            k.startswith(("stem.", "layer1.", "decoder4.", "segmentation_head."))
            for k in state_dict.keys()
        )
        if is_pretrained_unet:
            encoder_name = (
                "resnet50"
                if any(k.startswith("layer4.0.conv3.") for k in state_dict.keys())
                else "resnet34"
            )
            model: nn.Module = PretrainedEncoderUNet(
                encoder_name=encoder_name,
                num_classes=self.num_classes,
            )
            self.arch_name = f"unet-{encoder_name}"
        else:
            model = UNetArchitecture(in_channels=3, out_channels=self.num_classes)
            self.arch_name = "unet-scratch"

        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        self.model = model
        self.loaded = True

        # Optional sibling unet_config.json metadata
        cfg_path = weights_path.parent / "unet_config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.default_threshold = float(cfg.get("default_threshold", 0.5))
                if cfg.get("model_version"):
                    self.model_version = str(cfg["model_version"])
                inp = cfg.get("preprocessing", {}).get("input_size")
                if isinstance(inp, list) and len(inp) == 2:
                    self.input_size = (int(inp[0]), int(inp[1]))
            except (OSError, ValueError, TypeError):
                pass

    @torch.inference_mode()
    def predict_masks(
        self,
        input_array: np.ndarray,
        output_size: tuple[int, int],
        threshold: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """Return dict mapping lesion class -> binary uint8 mask (H, W) resized to original image."""
        if not self.loaded or self.model is None:
            raise RuntimeError("U-Net segmentation weights are not loaded.")

        active_thresh = self.default_threshold if threshold is None else float(threshold)
        tensor = torch.from_numpy(input_array).to(self.device, dtype=torch.float32)
        logits = self.model(tensor)
        probs = torch.sigmoid(logits)

        out_w, out_h = output_size
        resized = F.interpolate(
            probs, size=(out_h, out_w), mode="bilinear", align_corners=False
        )
        resized_np = resized.squeeze(0).detach().cpu().numpy()  # (C, H, W)

        masks: Dict[str, np.ndarray] = {}
        for idx, class_name in enumerate(LESION_CLASS_CHANNELS[: self.num_classes]):
            masks[class_name] = (resized_np[idx] >= active_thresh).astype(np.uint8)
        return masks
