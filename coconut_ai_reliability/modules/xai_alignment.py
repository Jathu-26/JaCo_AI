from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr
from .background_analysis import binary_mask


def alignment(heat: np.ndarray, symptom_mask: np.ndarray, threshold: float) -> dict:
    truth = binary_mask(symptom_mask, heat.shape)
    pred = heat >= threshold
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    total = np.maximum(heat, 0).sum()
    return {'iou': float(intersection / union) if union else 1.0,
            'dice': float(2 * intersection / (pred.sum() + truth.sum())) if pred.sum() + truth.sum() else 1.0,
            'attribution_in_symptoms': float(np.maximum(heat, 0)[truth].sum() / total) if total else float('nan')}


def background_attribution(heat: np.ndarray, foreground_mask: np.ndarray) -> float:
    foreground = binary_mask(foreground_mask, heat.shape)
    weights = np.maximum(heat, 0)
    return float(weights[~foreground].sum() / weights.sum()) if weights.sum() else float('nan')


def stability(original: np.ndarray, modified: np.ndarray) -> float:
    value = spearmanr(original.ravel(), modified.ravel()).statistic
    return float(value) if np.isfinite(value) else float('nan')
