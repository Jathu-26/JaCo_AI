from __future__ import annotations
import numpy as np
from scipy.integrate import trapezoid
from sklearn.metrics import average_precision_score, roc_auc_score


def selective(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    confidence = probs.max(axis=1)
    accepted = confidence >= threshold
    coverage = float(accepted.mean())
    risk = float(np.mean(probs.argmax(axis=1)[accepted] != labels[accepted])) if accepted.any() else np.nan
    return {'coverage': coverage, 'selective_risk': risk, 'accepted_accuracy': 1-risk if accepted.any() else np.nan, 'rejection_rate': 1-coverage}


def risk_coverage(probs: np.ndarray, labels: np.ndarray) -> dict:
    order = np.argsort(-probs.max(axis=1), kind='stable')
    errors = (probs.argmax(axis=1)[order] != labels[order]).astype(float)
    coverage = np.arange(1, len(labels)+1) / len(labels)
    risk = np.cumsum(errors) / np.arange(1, len(labels)+1)
    return {'coverage': coverage, 'risk': risk, 'aurc': float(trapezoid(np.r_[0, risk], np.r_[0, coverage]))}


def threshold_for_coverage(validation_probs: np.ndarray, target: float = .8) -> float:
    return float(np.quantile(validation_probs.max(axis=1), 1-target, method='lower'))


def ood_detection(id_probs: np.ndarray, ood_probs: np.ndarray) -> dict:
    score = np.r_[1-id_probs.max(axis=1), 1-ood_probs.max(axis=1)]
    truth = np.r_[np.zeros(len(id_probs)), np.ones(len(ood_probs))]
    return {'auroc': float(roc_auc_score(truth, score)), 'aupr': float(average_precision_score(truth, score))}
