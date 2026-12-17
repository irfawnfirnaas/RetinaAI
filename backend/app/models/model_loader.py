import json
import logging
from pathlib import Path
from typing import Optional

import torch

from app.core.config import Settings
from app.models.efficientnet import EfficientNetDRClassifier
from app.models.gradcam import GradCamGenerator
from app.models.unet import UNetLesionSegmentor
from app.schemas.common import ModelComponentHealth, ModelsHealthInfo

logger = logging.getLogger(__name__)


def resolve_torch_device(configured: str) -> str:
    value = (configured or "auto").strip().lower()
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return value


def _read_sidecar_model_version(weights_path: Path, config_name: str) -> Optional[str]:
    cfg_path = weights_path.parent / config_name
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        val = data.get("model_version")
        return str(val) if val else None
    except (OSError, ValueError, TypeError):
        return None


class ModelLoader:
    """Centralized startup loader and availability registry for RetinaAI models."""

    def __init__(self) -> None:
        self.device: str = "cpu"
        self.efficientnet: Optional[EfficientNetDRClassifier] = None
        self.unet: Optional[UNetLesionSegmentor] = None
        self.gradcam: Optional[GradCamGenerator] = None

        self.efficientnet_loaded: bool = False
        self.unet_loaded: bool = False
        self.gradcam_ready: bool = False

        self.efficientnet_model_version: Optional[str] = None
        self.unet_model_version: Optional[str] = None

        self.efficientnet_message: str = "Not initialized."
        self.unet_message: str = "Not initialized."
        self.gradcam_message: str = "Requires loaded EfficientNet-B3 model."

    def load_all(self, settings: Settings) -> None:
        """Load EfficientNet-B3, U-Net, and Grad-CAM hooks once at application startup."""
        self.device = resolve_torch_device(settings.model_device)
        self.efficientnet = None
        self.unet = None
        self.gradcam = None
        self.efficientnet_loaded = False
        self.unet_loaded = False
        self.gradcam_ready = False
        self.efficientnet_model_version = None
        self.unet_model_version = None

        eff_path = Path(settings.efficientnet_weights_path)
        if not eff_path.exists():
            self.efficientnet_message = (
                "EfficientNet-B3 weights file not found at configured path."
            )
            self.gradcam_message = "Grad-CAM unavailable without EfficientNet-B3 weights."
            logger.warning("EfficientNet-B3 weights missing at configured path.")
        else:
            try:
                classifier = EfficientNetDRClassifier(
                    num_classes=settings.efficientnet_num_classes,
                    device=self.device,
                )
                classifier.load_weights(eff_path)
                self.efficientnet = classifier
                self.efficientnet_loaded = True
                self.efficientnet_model_version = (
                    _read_sidecar_model_version(eff_path, "efficientnet_config.json")
                    or settings.model_version
                )
                self.efficientnet_message = (
                    f"Loaded EfficientNet-B3 ({classifier.backend_arch}) on {self.device}."
                )
                logger.info(self.efficientnet_message)

                if classifier.model is not None:
                    self.gradcam = GradCamGenerator(
                        model=classifier.model,
                        target_layer_name=settings.gradcam_target_layer,
                        device=self.device,
                    )
                    self.gradcam_ready = True
                    self.gradcam_message = (
                        f"Grad-CAM ready on layer '{self.gradcam.target_layer_name}'."
                    )
            except Exception as exc:
                self.efficientnet = None
                self.efficientnet_loaded = False
                self.gradcam = None
                self.gradcam_ready = False
                self.efficientnet_message = (
                    f"Failed to load EfficientNet-B3 weights ({type(exc).__name__})."
                )
                self.gradcam_message = "Grad-CAM unavailable due to EfficientNet load failure."
                logger.error("EfficientNet-B3 weight load failed: %s", type(exc).__name__)

        unet_path = Path(settings.unet_weights_path)
        if not unet_path.exists():
            self.unet_message = "U-Net weights file not found at configured path."
            logger.warning("U-Net weights missing at configured path.")
        else:
            try:
                segmentor = UNetLesionSegmentor(
                    num_classes=settings.unet_num_classes,
                    device=self.device,
                )
                segmentor.load_weights(unet_path)
                self.unet = segmentor
                self.unet_loaded = True
                self.unet_model_version = (
                    segmentor.model_version
                    or _read_sidecar_model_version(unet_path, "unet_config.json")
                    or settings.model_version
                )
                self.unet_message = (
                    f"Loaded U-Net lesion segmentor ({segmentor.arch_name}) on {self.device}."
                )
                logger.info(self.unet_message)
            except Exception as exc:
                self.unet = None
                self.unet_loaded = False
                self.unet_message = f"Failed to load U-Net weights ({type(exc).__name__})."
                logger.error("U-Net weight load failed: %s", type(exc).__name__)

    def get_health(self, settings: Settings) -> ModelsHealthInfo:
        eff_exists = Path(settings.efficientnet_weights_path).exists()
        unet_exists = Path(settings.unet_weights_path).exists()
        return ModelsHealthInfo(
            efficientnet=ModelComponentHealth(
                available=self.efficientnet_loaded,
                loaded=self.efficientnet_loaded,
                device=self.device,
                weights_configured=eff_exists,
                message=self.efficientnet_message,
            ),
            unet=ModelComponentHealth(
                available=self.unet_loaded,
                loaded=self.unet_loaded,
                device=self.device,
                weights_configured=unet_exists,
                message=self.unet_message,
            ),
            gradcam=ModelComponentHealth(
                available=self.gradcam_ready,
                loaded=self.gradcam_ready,
                device=self.device,
                weights_configured=eff_exists,
                message=self.gradcam_message,
            ),
        )


model_loader = ModelLoader()
