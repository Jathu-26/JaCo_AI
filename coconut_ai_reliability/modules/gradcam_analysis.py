from __future__ import annotations
import cv2
import numpy as np
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from .model_loader import target_layer
from .preprocessing import tensor_image


METHODS = {'Grad-CAM': GradCAM, 'Grad-CAM++': GradCAMPlusPlus, 'Eigen-CAM': EigenCAM}


def heatmaps(model, name: str, image: np.ndarray, config: dict, device: str, target: int) -> dict[str, np.ndarray]:
    x = tensor_image(image, config).to(device)
    result = {}
    for label, cls in METHODS.items():
        with cls(model=model, target_layers=[target_layer(model, name)]) as cam:
            targets = None if label == 'Eigen-CAM' else [ClassifierOutputTarget(target)]
            heat = cam(input_tensor=x, targets=targets)[0]
            result[label] = cv2.resize(heat, (image.shape[1], image.shape[0]))
    return result


def overlay(image: np.ndarray, heat: np.ndarray, opacity: float) -> np.ndarray:
    colored = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1) * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip((1 - opacity) * image + opacity * colored, 0, 255))
