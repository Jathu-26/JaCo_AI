from __future__ import annotations
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError


def read_image(source: str | Path | bytes) -> np.ndarray:
    try:
        image = Image.open(BytesIO(source) if isinstance(source, bytes) else source)
        image.verify()
        image = Image.open(BytesIO(source) if isinstance(source, bytes) else source).convert('RGB')
        if image.width < 8 or image.height < 8:
            raise ValueError('Image must be at least 8 by 8 pixels')
        return np.asarray(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Invalid image; upload a PNG or JPEG') from exc


def resize(image: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(image.astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR))


def tensor_image(image: np.ndarray, config: dict) -> torch.Tensor:
    p = config['preprocessing']
    x = resize(image, int(p['size'])).astype(np.float32) / 255
    x = (x - np.asarray(p['mean'], dtype=np.float32)) / np.asarray(p['std'], dtype=np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)
