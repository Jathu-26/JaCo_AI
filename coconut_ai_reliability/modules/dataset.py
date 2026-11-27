from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from .preprocessing import read_image


def samples(root: Path, split: str, classes: list[str]) -> list[tuple[Path,int]]:
    result = []
    for i, name in enumerate(classes):
        folder = root / split / name
        if folder.exists():
            result += [(p,i) for p in sorted(folder.rglob('*')) if p.suffix.lower() in ('.jpg','.jpeg','.png')]
    return result


def leakage_report(root: Path, classes: list[str]) -> list[dict]:
    from .duplicate_review import blockers
    return [{'kind': 'exact' if item['exact'] else 'source' if item.get('source_match') else 'near_review',
             'first': item['first'], 'second': item['second'], 'ssim': item['ssim'],
             'status': item['status'], 'pair_id': item['pair_id']}
            for item in blockers(root.parent, classes)]
