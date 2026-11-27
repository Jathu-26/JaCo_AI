from __future__ import annotations
import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import f1_score


def paired_bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, metric='accuracy', repeats=2000, seed=42) -> dict:
    if not (len(y) == len(a) == len(b)) or len(y) == 0: raise ValueError('Aligned nonempty arrays required')
    rng = np.random.default_rng(seed)
    def score(t, p): return float(np.mean(t == p)) if metric == 'accuracy' else float(f1_score(t, p, average='macro', zero_division=0))
    effect = score(y,b)-score(y,a)
    differences = [score(y[idx],b[idx])-score(y[idx],a[idx]) for idx in (rng.integers(0,len(y),len(y)) for _ in range(repeats))]
    return {'effect': effect, 'ci_low': float(np.quantile(differences,.025)), 'ci_high': float(np.quantile(differences,.975)), 'n': len(y)}


def mcnemar(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    ac, bc = a == y, b == y
    ab = int(np.sum(ac & ~bc)); ba = int(np.sum(~ac & bc))
    return {'a_only_correct': ab, 'b_only_correct': ba, 'p_value': float(binomtest(min(ab,ba), ab+ba, .5).pvalue) if ab+ba else 1.0, 'effect_accuracy': float(bc.mean()-ac.mean())}


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    difference = np.asarray(b)-np.asarray(a)
    if len(difference) == 0: raise ValueError('Empty pairs')
    return {'median_difference': float(np.median(difference)), 'p_value': float(wilcoxon(difference).pvalue) if np.any(difference) else 1.0, 'n': len(difference)}


def holm(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p))) * p[order]))
    return adjusted.tolist()
