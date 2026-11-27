from __future__ import annotations

import cv2
import numpy as np

from .background_analysis import binary_mask
from .robustness import corrupt


def combined_effects(image: np.ndarray, effects: list[str], brightness: float, blur: float, noise: float, seed: int) -> np.ndarray:
    """Apply selected effects in a stable order for a single downloadable result."""
    result = image.copy()
    for effect, strength in (('brightness', brightness), ('blur', blur), ('noise', noise)):
        if effect in effects:
            result = corrupt(result, effect, strength, seed)
    return result


def foreground_mask(image: np.ndarray, supplied_mask: np.ndarray | None = None) -> np.ndarray:
    """Return a foreground mask, using GrabCut when no mask is supplied."""
    if supplied_mask is not None:
        return binary_mask(supplied_mask, image.shape[:2])

    height, width = image.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    small = cv2.resize(image, (max(8, round(width * scale)), max(8, round(height * scale))))
    small_height, small_width = small.shape[:2]
    margin_x = max(1, round(small_width * .05))
    margin_y = max(1, round(small_height * .05))
    rectangle = (margin_x, margin_y, small_width - 2 * margin_x, small_height - 2 * margin_y)
    if rectangle[2] < 2 or rectangle[3] < 2:
        raise ValueError('Image is too small for automatic foreground separation')
    mask = np.zeros((small_height, small_width), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(small, mask, rectangle, background, foreground, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error as exc:
        raise ValueError('Automatic separation failed. Upload a foreground mask instead.') from exc
    result = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    result = cv2.resize(result, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not result.any() or result.all():
        raise ValueError('Automatic separation could not find both regions. Upload a foreground mask instead.')
    return result


def separated_images(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create transparent PNG-ready foreground and background images."""
    alpha = np.where(mask, 255, 0).astype(np.uint8)
    return np.dstack((image, alpha)), np.dstack((image, 255 - alpha))


def replace_background(image: np.ndarray, mask: np.ndarray, background: np.ndarray | tuple[int, int, int]) -> np.ndarray:
    """Keep the foreground and replace everything behind it."""
    if isinstance(background, tuple):
        new_background = np.empty_like(image)
        new_background[:] = background
    else:
        new_background = cv2.resize(background, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.where(mask[..., None], image, new_background)
