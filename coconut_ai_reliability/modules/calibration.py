from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from .prediction import probabilities


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> tuple[float, np.ndarray]:
    if bins < 2: raise ValueError('bins must be at least 2')
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    score = 0.0
    for i in range(bins):
        selected = (confidence >= edges[i]) & ((confidence <= edges[i+1]) if i == bins-1 else (confidence < edges[i+1]))
        count = int(selected.sum())
        acc = float(correct[selected].mean()) if count else np.nan
        conf = float(confidence[selected].mean()) if count else np.nan
        if count: score += count / len(labels) * abs(acc-conf)
        rows.append((edges[i], edges[i+1], count, acc, conf))
    return float(score), np.asarray(rows)


def metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0, bins: int = 15) -> dict:
    p = probabilities(logits, temperature)
    n = len(labels)
    if n == 0: raise ValueError('No labelled samples')
    truth = np.eye(p.shape[1])[labels]
    return {'accuracy': float(np.mean(p.argmax(axis=1) == labels)),
            'nll': float(-np.log(np.clip(p[np.arange(n), labels], 1e-15, 1)).mean()),
            'brier': float(np.sum((p-truth)**2, axis=1).mean()),
            'ece': ece(p, labels, bins)[0]}


def fit_temperature(validation_logits: np.ndarray, validation_labels: np.ndarray) -> float:
    if len(validation_labels) == 0: raise ValueError('Validation data required')
    result = minimize_scalar(lambda log_t: metrics(validation_logits, validation_labels, np.exp(log_t))['nll'], bounds=(-4, 4), method='bounded')
    if not result.success: raise RuntimeError('Temperature optimisation failed')
    return float(np.exp(result.x))
