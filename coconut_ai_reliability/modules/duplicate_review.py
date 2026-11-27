"""Reviewable cross-split duplicate screening; ambiguous matches block training."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Local structural similarity on 96 px grayscale previews."""
    a = cv2.resize(left, (96, 96)).astype(np.float32)
    b = cv2.resize(right, (96, 96)).astype(np.float32)
    mean_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mean_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    var_a = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mean_a * mean_a
    var_b = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mean_b * mean_b
    covariance = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mean_a * mean_b
    numerator = (2 * mean_a * mean_b + 6.5025) * (2 * covariance + 58.5225)
    denominator = (mean_a * mean_a + mean_b * mean_b + 6.5025) * (var_a + var_b + 58.5225)
    return float(np.clip(np.mean(numerator / np.maximum(denominator, 1e-8)), -1, 1))


def _features(path: Path) -> tuple[str, int, np.ndarray]:
    with Image.open(path) as picture:
        rgb = np.asarray(picture.convert('RGB'))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    fingerprint = int(''.join('1' if value > small.mean() else '0' for value in small.flat), 2)
    return hashlib.sha256(rgb.tobytes()).hexdigest(), fingerprint, cv2.resize(gray, (96, 96))


def _buckets(fingerprint: int):
    # Any pair within four bits shares at least one of five disjoint chunks.
    for index, shift in enumerate((0, 13, 26, 39, 52)):
        yield index, (fingerprint >> shift) & ((1 << (12 if index == 4 else 13)) - 1)


def pair_id(first: str, second: str) -> str:
    return hashlib.sha256('\n'.join(sorted((first, second))).encode()).hexdigest()[:24]


def review_path(root: Path) -> Path:
    return root / 'results' / 'duplicate_review.json'


def load_review(root: Path) -> dict:
    path = review_path(root)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'items': [], 'scanned_utc': None}


def _write(root: Path, value: dict) -> None:
    path = review_path(root); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def scan(root: Path, classes: list[str]) -> dict:
    """Exact matches are confirmed; high-similarity candidates need human review."""
    old = {item['pair_id']: item for item in load_review(root)['items']}
    images = []
    for split in ('train', 'validation', 'test'):
        for label in classes:
            folder = root / 'data' / split / label
            if folder.exists():
                for path in sorted(folder.rglob('*')):
                    if path.suffix.lower() in ('.png', '.jpg', '.jpeg'):
                        images.append((path, split, label))
    indexed: dict[tuple[int, int], list[int]] = {}
    exact: dict[str, list[int]] = {}
    sources: dict[str, list[int]] = {}
    features = []
    items = []
    for index, (path, split, label) in enumerate(images):
        digest, fingerprint, preview = _features(path)
        relative = path.relative_to(root).as_posix()
        candidates = set(exact.get(digest, []))
        source_id = path.stem.split('_', 1)[0]
        if len(source_id) >= 16: candidates.update(sources.get(source_id, []))
        for key in _buckets(fingerprint): candidates.update(indexed.get(key, []))
        for prior in sorted(candidates):
            previous_path, previous_split, previous_label = images[prior]
            if previous_split == split: continue
            previous_digest, previous_hash, previous_preview = features[prior]
            distance = (fingerprint ^ previous_hash).bit_count()
            source_match = len(source_id) >= 16 and previous_path.stem.split('_', 1)[0] == source_id
            if digest != previous_digest and not source_match and distance > 4: continue
            ssim = 1.0 if digest == previous_digest else similarity(preview, previous_preview)
            if digest != previous_digest and not source_match and ssim < .88: continue
            previous_relative = previous_path.relative_to(root).as_posix()
            identifier = pair_id(previous_relative, relative)
            earlier = old.get(identifier, {})
            same_content = earlier.get('first_sha256') == previous_digest and earlier.get('second_sha256') == digest
            items.append({'pair_id': identifier, 'first': previous_relative, 'second': relative,
                          'first_sha256': previous_digest, 'second_sha256': digest,
                          'first_name': previous_path.name, 'second_name': path.name,
                          'first_split': previous_split, 'second_split': split,
                          'first_label': previous_label, 'second_label': label,
                          'exact': digest == previous_digest, 'source_match': source_match,
                          'phash_distance': distance,
                          'ssim': round(ssim, 4),
                          'status': 'confirmed' if digest == previous_digest or source_match else earlier.get('status', 'unreviewed') if same_content else 'unreviewed',
                          'reviewed_utc': earlier.get('reviewed_utc') if same_content else None})
        features.append((digest, fingerprint, preview))
        exact.setdefault(digest, []).append(index)
        if len(source_id) >= 16: sources.setdefault(source_id, []).append(index)
        for key in _buckets(fingerprint): indexed.setdefault(key, []).append(index)
    report = {'scanned_utc': datetime.now(timezone.utc).isoformat(), 'criteria':
              'Exact decoded-pixel SHA-256 or 8x8 average-hash distance <=4 plus 96px grayscale SSIM >=0.88',
              'items': items}
    _write(root, report)
    return report


def set_decision(root: Path, identifier: str, decision: str) -> None:
    if decision not in ('confirmed', 'rejected'): raise ValueError('Invalid duplicate decision')
    report = load_review(root)
    matches = [item for item in report['items'] if item['pair_id'] == identifier]
    if len(matches) != 1: raise ValueError('Unknown candidate pair')
    if (matches[0]['exact'] or matches[0].get('source_match')) and decision == 'rejected':
        raise ValueError('Exact or same-source duplicates cannot be rejected')
    matches[0]['status'] = decision
    matches[0]['reviewed_utc'] = datetime.now(timezone.utc).isoformat()
    _write(root, report)


def blockers(root: Path, classes: list[str]) -> list[dict]:
    # Re-scan at training time so a stale review cannot conceal changed split files.
    return [item for item in scan(root, classes)['items'] if item['status'] != 'rejected']


def rebuild_profile(root: Path, classes: list[str], name: str, *,
                    train: float = .70, validation: float = .15, seed: int = 42) -> tuple[Path, dict]:
    """Copy a prepared dataset into a new reviewed, group-aware Studio profile."""
    from .labeling import _write_manifest, library_path
    from .studio import create_profile
    from .studio_split import split_studio

    report = scan(root, classes)
    folder = create_profile(root, name, classes)
    rows = []
    try:
        review_target = review_path(folder)
        review_target.parent.mkdir(parents=True, exist_ok=True)
        review_target.write_text(json.dumps(report, indent=2), encoding='utf-8')
        for split in ('train', 'validation', 'test'):
            for label in classes:
                source_dir = root / 'data' / split / label
                if not source_dir.exists(): continue
                for source in sorted(source_dir.rglob('*')):
                    if source.suffix.lower() not in ('.png', '.jpg', '.jpeg'): continue
                    relative = source.relative_to(root).as_posix()
                    image_id = hashlib.sha256(relative.encode('utf-8')).hexdigest()[:32]
                    destination = library_path(folder) / label / f'{image_id}.png'
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(source) as picture:
                        rgb = picture.convert('RGB')
                        digest = hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest()
                        width, height = rgb.size
                        rgb.save(destination, format='PNG')
                    now = datetime.now(timezone.utc).isoformat()
                    rows.append({'image_id': image_id, 'original_name': relative, 'label': label,
                                 'sha256': digest, 'source': 'prepared dataset review',
                                 'reviewed': 'true', 'created_utc': now, 'updated_utc': now,
                                 'width': width, 'height': height, 'source_group': '',
                                 'dataset_version': 1})
        _write_manifest(folder, rows)
        outcome = split_studio(folder, train, validation, seed)
        return folder, outcome
    except Exception:
        # Keep the incomplete profile available for inspection rather than removing data.
        raise
