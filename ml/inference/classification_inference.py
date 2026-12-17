"""
Standalone RetinaAI EfficientNet-B3 classification inference module.

Independent of Google Colab or Google Drive; directly compatible with FastAPI backend.
"""

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
from PIL import Image
import timm
import torch

try:
    from ml.preprocessing.preprocessing import preprocess_image_file, preprocess_pil_image
except ImportError:
    from preprocessing import preprocess_image_file, preprocess_pil_image  # type: ignore

DR_SEVERITY_LABELS: Dict[int, str] = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


class EfficientNetInferencePipeline:
    """Loads exported `efficientnet_b3_best.pth` and runs 5-stage DR classification."""

    def __init__(
        self,
        weights_path: Union[str, Path],
        device: str = "auto",
        model_version: str = "efficientnet-b3-v1.0.0",
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_version = model_version
        self.model = timm.create_model(
            "efficientnet_b3", pretrained=False, num_classes=5
        )

        checkpoint = torch.load(
            Path(weights_path), map_location=self.device, weights_only=True
        )
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_tensor(self, input_array: np.ndarray) -> Dict[str, Any]:
        tensor = torch.from_numpy(input_array).to(self.device, dtype=torch.float32)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

        grade = int(np.argmax(probs))
        return {
            "predicted_grade": grade,
            "severity_label": DR_SEVERITY_LABELS[grade],
            "dr_present": grade > 0,
            "grade_probabilities": {
                str(i): round(float(probs[i]), 6) for i in range(5)
            },
            "confidence": round(float(probs[grade]), 6),
            "model_version": self.model_version,
        }

    def predict_image(self, image: Union[str, Path, Image.Image]) -> Dict[str, Any]:
        if isinstance(image, (str, Path)):
            arr = preprocess_image_file(image)
        else:
            arr = preprocess_pil_image(image)
        return self.predict_tensor(arr)
