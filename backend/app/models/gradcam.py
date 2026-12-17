import threading
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_target_layer(model: nn.Module, target_layer_name: str) -> nn.Module:
    named = dict(model.named_modules())
    if target_layer_name in named:
        return named[target_layer_name]

    # Fallback: locate the last Conv2d layer in the classification backbone
    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Unable to locate a convolutional target layer for Grad-CAM.")
    return last_conv


class GradCamGenerator:
    """Computes Grad-CAM spatial attention maps for EfficientNet-B3 classification."""

    def __init__(
        self,
        model: nn.Module,
        target_layer_name: str = "conv_head",
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.target_layer_name = target_layer_name
        self.target_layer = _resolve_target_layer(model, target_layer_name)
        self._lock = threading.Lock()

    def generate(
        self,
        input_array: np.ndarray,
        target_class: int,
        output_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        Compute normalized Grad-CAM activation map in [0, 1] resized to (width, height).
        Classification explainability only — not pixel-level lesion segmentation.
        """
        with self._lock:
            activations: list[torch.Tensor] = []
            gradients: list[torch.Tensor] = []

            def forward_hook(_module, _inp, output):
                activations.append(output.detach())

            def backward_hook(_module, _grad_in, grad_out):
                if grad_out and grad_out[0] is not None:
                    gradients.append(grad_out[0].detach())

            fwd_handle = self.target_layer.register_forward_hook(forward_hook)
            bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)
            prev_grad_flags = [p.requires_grad for p in self.model.parameters()]

            try:
                self.model.eval()
                for p in self.model.parameters():
                    p.requires_grad_(True)
                self.model.zero_grad(set_to_none=True)

                tensor = torch.from_numpy(input_array).to(self.device, dtype=torch.float32)
                tensor.requires_grad_(True)

                logits = self.model(tensor)
                if not 0 <= target_class < logits.shape[1]:
                    raise ValueError(
                        f"target_class={target_class} out of range [0, {logits.shape[1] - 1}]."
                    )
                score = logits[0, target_class]
                score.backward()

                if not activations or not gradients:
                    raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

                act = activations[0]  # (1, C, H', W')
                grad = gradients[0]  # (1, C, H', W')
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = F.relu(torch.sum(weights * act, dim=1, keepdim=True))

                out_w, out_h = output_size
                cam_resized = F.interpolate(
                    cam, size=(out_h, out_w), mode="bilinear", align_corners=False
                )
                cam_np = cam_resized.squeeze().detach().cpu().numpy().astype(np.float32)

                max_val = float(cam_np.max())
                min_val = float(cam_np.min())
                if max_val - min_val > 1e-8:
                    cam_np = (cam_np - min_val) / (max_val - min_val)
                else:
                    cam_np = np.zeros_like(cam_np, dtype=np.float32)
                return cam_np
            finally:
                fwd_handle.remove()
                bwd_handle.remove()
                self.model.zero_grad(set_to_none=True)
                for p, flag in zip(self.model.parameters(), prev_grad_flags):
                    p.requires_grad_(flag)
