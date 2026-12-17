from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict

import numpy as np
import timm
import torch
import torch.nn as nn
from torchvision import models as tv_models

SEVERITY_LABELS: Dict[int, str] = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


def extract_state_dict(checkpoint: object) -> Dict[str, torch.Tensor]:
    """Normalize Colab/PyTorch checkpoint containers into a flat state_dict."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model", "net"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("Unsupported checkpoint format; expected a state_dict mapping.")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in checkpoint.items():
        new_key = k
        if new_key.startswith("module."):
            new_key = new_key[len("module.") :]
        if new_key.startswith("model."):
            new_key = new_key[len("model.") :]
        cleaned[new_key] = v
    return cleaned


@dataclass
class ClassificationOutput:
    predicted_grade: int
    severity_label: str
    dr_present: bool
    grade_probabilities: Dict[str, float]
    confidence: float
    uncertainty: float


class EfficientNetDRClassifier:
    """EfficientNet-B3 five-stage Diabetic Retinopathy severity classifier."""

    def __init__(self, num_classes: int = 5, device: str = "cpu") -> None:
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.model: nn.Module | None = None
        self.backend_arch: str = "timm"
        self.loaded: bool = False

    def load_weights(self, weights_path: Path) -> None:
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        state_dict = extract_state_dict(checkpoint)

        # Detect torchvision vs timm state_dict layout
        is_torchvision = any(k.startswith("features.") for k in state_dict.keys())
        if is_torchvision:
            model = tv_models.efficientnet_b3(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, self.num_classes)
            self.backend_arch = "torchvision"
        else:
            model = timm.create_model(
                "efficientnet_b3", pretrained=False, num_classes=self.num_classes
            )
            self.backend_arch = "timm"

        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        self.model = model
        self.loaded = True

    @torch.inference_mode()
    def predict(self, input_array: np.ndarray) -> ClassificationOutput:
        if not self.loaded or self.model is None:
            raise RuntimeError("EfficientNet-B3 model weights are not loaded.")

        tensor = torch.from_numpy(input_array).to(self.device, dtype=torch.float32)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

        predicted_grade = int(np.argmax(probs))
        confidence = float(probs[predicted_grade])

        # Normalized Shannon entropy in [0, 1]
        eps = 1e-12
        entropy = -float(np.sum(probs * np.log(np.clip(probs, eps, 1.0))))
        uncertainty = min(1.0, max(0.0, entropy / math.log(self.num_classes)))

        grade_probs = {str(i): round(float(probs[i]), 6) for i in range(self.num_classes)}

        return ClassificationOutput(
            predicted_grade=predicted_grade,
            severity_label=SEVERITY_LABELS.get(predicted_grade, f"Grade {predicted_grade}"),
            dr_present=predicted_grade > 0,
            grade_probabilities=grade_probs,
            confidence=round(confidence, 6),
            uncertainty=round(uncertainty, 6),
        )
