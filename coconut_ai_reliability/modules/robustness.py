from __future__ import annotations
import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def corrupt(image: np.ndarray, kind: str, severity: float, seed: int = 42) -> np.ndarray:
    if kind == 'brightness':
        return np.clip(image.astype(np.float32) * severity, 0, 255).astype(np.uint8)
    if kind == 'blur':
        sigma = max(float(severity), 0.01)
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    if kind == 'noise':
        noise = np.random.default_rng(seed).normal(0, severity, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    raise ValueError(f'Unknown corruption: {kind}')


def classification_metrics(y_true, clean, modified, class_count: int) -> dict:
    labels = list(range(class_count))
    return {'accuracy': accuracy_score(y_true, modified),
            'macro_f1': f1_score(y_true, modified, labels=labels, average='macro', zero_division=0),
            'per_class_recall': recall_score(y_true, modified, labels=labels, average=None, zero_division=0).tolist(),
            'accuracy_reduction': accuracy_score(y_true, clean) - accuracy_score(y_true, modified),
            'macro_f1_reduction': f1_score(y_true, clean, labels=labels, average='macro', zero_division=0) - f1_score(y_true, modified, labels=labels, average='macro', zero_division=0),
            'flip_rate': float(np.mean(np.asarray(clean) != np.asarray(modified)))}
