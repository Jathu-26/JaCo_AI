"""Prepare a reproducible, duplicate-grouped split from the downloaded dataset."""
from __future__ import annotations
import argparse
import hashlib
import os
import random
import shutil
from pathlib import Path
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent


def fingerprint(path: Path) -> tuple[str, str]:
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        exact = hashlib.sha256(rgb.tobytes()).hexdigest()
        small = np.asarray(rgb.convert('L').resize((8, 8)), dtype=np.float32)
        perceptual = ''.join(map(str, (small > small.mean()).astype(np.uint8).ravel()))
    return exact, perceptual


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-fraction', type=float, default=.70)
    parser.add_argument('--validation-fraction', type=float, default=.15)
    args = parser.parse_args()
    if not (0 < args.train_fraction < 1 and 0 < args.validation_fraction < 1 and args.train_fraction + args.validation_fraction < 1):
        raise SystemExit('Split fractions must be positive and sum to less than one')
    source = args.source.resolve()
    config = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    destination = ROOT / 'data'
    if not source.is_dir():
        raise SystemExit(f'Dataset source does not exist: {source}')
    if any(any((destination / split).rglob(pattern)) for split in ('train', 'validation', 'test') for pattern in ('*.jpg', '*.jpeg', '*.png')):
        raise SystemExit('Destination already has images; refusing to mix or replace an existing split')
    rng = random.Random(args.seed)
    for name in config['classes']:
        folder = source / name
        if not folder.is_dir():
            raise SystemExit(f'Missing class folder: {folder}')
        paths = sorted(p for p in folder.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        groups: dict[str, list[Path]] = {}
        for path in paths:
            exact, perceptual = fingerprint(path)
            groups.setdefault(perceptual, []).append(path)
        bundles = list(groups.values())
        rng.shuffle(bundles)
        counts = {'train': 0, 'validation': 0, 'test': 0}
        targets = {'train': args.train_fraction * len(paths), 'validation': args.validation_fraction * len(paths),
                   'test': (1-args.train_fraction-args.validation_fraction) * len(paths)}
        for bundle in bundles:
            split = max(counts, key=lambda s: targets[s] - counts[s])
            target = destination / split / name
            target.mkdir(parents=True, exist_ok=True)
            for path in bundle:
                unique = hashlib.sha256(str(path).encode()).hexdigest()[:12]
                output = target / f'{path.stem}_{unique}{path.suffix.lower()}'
                try:
                    os.link(path, output)
                except OSError:
                    shutil.copy2(path, output)
                counts[split] += 1
        print(f'{name}: {counts}')
    print('Dataset split prepared. Review the Dataset Explorer duplicate report before training.')


if __name__ == '__main__':
    main()
