"""Disk-backed snapshots of measured audits and their source images."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re

import numpy as np
from PIL import Image


def _run_folder(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r'[0-9a-f]{32}', run_id):
        raise ValueError('Invalid audit identifier')
    return root / 'results' / 'audits' / run_id


def list_runs(root: Path) -> list[str]:
    directory = root / 'results' / 'audits'
    return sorted((p.name for p in directory.iterdir() if (p / 'run.json').is_file()), reverse=True) if directory.exists() else []


def save_run(root: Path, run: dict, images: dict[str, np.ndarray]) -> None:
    folder = _run_folder(root, run['run_id'])
    folder.mkdir(parents=True, exist_ok=True)
    for image_id, image in images.items():
        digest = hashlib.sha256(image_id.encode()).hexdigest()
        path = folder / 'originals' / f'{digest}.png'
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            Image.fromarray(image.astype(np.uint8)).save(path)
    def convert(value, trail=''):
        if isinstance(value, np.ndarray):
            path = folder / 'arrays' / (hashlib.sha256(trail.encode()).hexdigest() + '.npy')
            path.parent.mkdir(exist_ok=True)
            if not path.exists(): np.save(path, value, allow_pickle=False)
            return {'__array_file__': path.relative_to(folder).as_posix()}
        if isinstance(value, dict): return {str(key):convert(item,trail+'/'+str(key)) for key,item in value.items()}
        if isinstance(value, list): return [convert(item,trail+'/'+str(index)) for index,item in enumerate(value)]
        if isinstance(value, np.generic): return value.item()
        return value
    payload = convert(run)
    payload['image_ids'] = list(images)
    target = folder / 'run.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(target)


def load_run(root: Path, run_id: str) -> tuple[dict, dict[str, np.ndarray]]:
    folder = _run_folder(root, run_id)
    value = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    ids = value.pop('image_ids')
    def restore(item):
        if isinstance(item, dict) and set(item) == {'__array_file__'}:
            path = (folder / item['__array_file__']).resolve()
            if not path.is_relative_to(folder.resolve()): raise ValueError('Unsafe array path')
            return np.load(path, allow_pickle=False)
        if isinstance(item, dict): return {key:restore(content) for key,content in item.items()}
        if isinstance(item, list): return [restore(content) for content in item]
        return item
    run = restore(value)
    images = {image_id:np.asarray(Image.open(folder / 'originals' / (hashlib.sha256(image_id.encode()).hexdigest()+'.png')).convert('RGB')) for image_id in ids}
    return run, images
