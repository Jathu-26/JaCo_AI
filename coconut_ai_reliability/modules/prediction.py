from __future__ import annotations
import time
import numpy as np
import torch
from .preprocessing import tensor_image


@torch.inference_mode()
def logits_for(model: torch.nn.Module, image: np.ndarray, config: dict, device: str) -> tuple[np.ndarray, float]:
    x = tensor_image(image, config).to(device)
    start = time.perf_counter()
    out = model(x).detach().cpu().numpy()[0]
    return out, (time.perf_counter() - start) * 1000


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    x = np.asarray(logits, dtype=np.float64) / temperature
    x -= x.max(axis=-1, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=-1, keepdims=True)


def predict(model, image, config, device, temperature=1.0):
    logits, latency = logits_for(model, image, config, device)
    p = probabilities(logits, temperature)
    return {'class': config['classes'][int(p.argmax())], 'confidence': float(p.max()), 'probabilities': p, 'logits': logits, 'latency_ms': latency}
