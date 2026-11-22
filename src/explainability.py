from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pytorch_grad_cam import EigenCAM, GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.config import DEVICE


def explain_image(model: torch.nn.Module, image_path: str | Path, transform, method_name: str) -> np.ndarray:
    if GradCAM is None or ClassifierOutputTarget is None:
        raise ImportError("pytorch-grad-cam is required to generate XAI explanations")

    method_map = {
        "GradCAM": GradCAM,
        "GradCAM++": GradCAMPlusPlus,
        "EigenCAM": EigenCAM,
    }
    if method_name not in method_map:
        raise ValueError(f"Unsupported XAI method: {method_name}")

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    model.eval()

    target_layer = model.layer4[-1]
    cam = method_map[method_name](
        model=model,
        target_layers=[target_layer],
    )
    prediction = model(tensor).argmax(dim=1).item()
    grayscale_cam = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(prediction)])
    return grayscale_cam[0, :]


def binarize_heatmap(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (heatmap >= threshold).astype(np.uint8)
