from __future__ import annotations
import numpy as np
from .preprocessing import resize


def binary_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image
    from io import BytesIO
    m = Image.fromarray(mask.astype(np.uint8)).convert('L').resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    out = np.asarray(m) >= 128
    if out.mean() < .01 or out.mean() > .99:
        raise ValueError('Foreground mask must contain meaningful foreground and background areas')
    return out


def interventions(image: np.ndarray, mask: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    m = binary_mask(mask, image.shape[:2])[..., None]
    mean = np.broadcast_to(np.mean(image, axis=(0, 1)).astype(np.uint8), image.shape)
    rng = np.random.default_rng(seed)
    replacement = rng.permutation(image.reshape(-1, 3)).reshape(image.shape)
    return {'original': image, 'foreground_only': np.where(m, image, mean),
            'background_only': np.where(m, mean, image), 'background_replaced': np.where(m, image, replacement),
            'foreground_control': np.where(m, replacement, image)}
