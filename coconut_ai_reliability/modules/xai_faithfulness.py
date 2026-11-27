from __future__ import annotations
import cv2
import numpy as np
from scipy.integrate import trapezoid
from .prediction import predict


def curves(model, image, heat, target: int, config: dict, device: str, steps: int = 20, blocks: int = 14):
    h, w = image.shape[:2]
    small = cv2.resize(heat.astype(np.float32), (blocks, blocks), interpolation=cv2.INTER_AREA)
    order = np.argsort(-small.ravel(), kind='stable')
    baseline = cv2.GaussianBlur(image, (0, 0), sigmaX=max(h, w) / 12)
    xs = np.linspace(0, 1, steps + 1)
    deletion, insertion = [], []
    for fraction in xs:
        chosen = np.zeros(blocks * blocks, np.uint8)
        chosen[order[:int(round(fraction * len(order)))]] = 1
        mask = cv2.resize(chosen.reshape(blocks, blocks), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)[..., None]
        deletion.append(predict(model, np.where(mask, baseline, image), config, device)['probabilities'][target])
        insertion.append(predict(model, np.where(mask, image, baseline), config, device)['probabilities'][target])
    return {'fraction': xs, 'deletion': np.asarray(deletion), 'insertion': np.asarray(insertion),
            'deletion_auc': float(trapezoid(deletion, xs)), 'insertion_auc': float(trapezoid(insertion, xs))}
