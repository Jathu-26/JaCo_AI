"""Reproducible group-aware splitting of a reviewed Dataset Studio library."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from .labeling import library_path, read_manifest
from .studio import read_profile, update_profile


def _hash(path: Path) -> tuple[int, np.ndarray]:
    with Image.open(path) as image:
        gray = np.asarray(image.convert('L'), dtype=np.uint8)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    fingerprint = int(''.join('1' if value > small.mean() else '0' for value in small.flat), 2)
    return fingerprint, cv2.resize(gray, (96, 96))


def split_studio(folder: Path, train: float = .70, validation: float = .15, seed: int = 42) -> dict:
    if not (0 < train < 1 and 0 < validation < 1 and train + validation < 1):
        raise ValueError('Split fractions must be positive and sum to less than one')
    if any(any((folder / 'data' / split).rglob('*.png')) for split in ('train', 'validation', 'test')):
        raise ValueError('This dataset already has an active split; create a new dataset version to resplit')
    profile = read_profile(folder)
    rows = [row for row in read_manifest(folder) if row['reviewed'] == 'true' and row['label'] in profile['classes']]
    if len(rows) < 3:
        raise ValueError('At least three verified labelled images are required')
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        parents[find(right)] = find(left)

    from .duplicate_review import load_review, pair_id, similarity
    reviewed = {item['pair_id']: item['status'] for item in load_review(folder)['items']}
    fingerprints = []; previews = []
    for row in rows:
        path = library_path(folder) / row['label'] / (row['image_id'] + '.png')
        if not path.is_file(): raise FileNotFoundError(path)
        fingerprint, preview = _hash(path)
        fingerprints.append(fingerprint); previews.append(preview)
    for i, row in enumerate(rows):
        for j in range(i):
            same_group = bool(row['source_group'] and row['source_group'] == rows[j]['source_group'])
            same_source = row['sha256'] == rows[j]['sha256']
            decision = reviewed.get(pair_id(rows[i]['original_name'], rows[j]['original_name']))
            near = (decision in ('confirmed', 'unreviewed') if decision is not None else
                    (fingerprints[i] ^ fingerprints[j]).bit_count() <= 4 and
                    similarity(previews[i], previews[j]) >= .88)
            if decision == 'rejected': near = False
            if same_group or same_source or near: union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(len(rows)): groups.setdefault(find(i), []).append(i)
    bundles = list(groups.values())
    random.Random(seed).shuffle(bundles)
    bundles.sort(key=len, reverse=True)
    fractions = {'train': train, 'validation': validation, 'test': 1 - train - validation}
    counts = {split: Counter() for split in fractions}
    totals = Counter(row['label'] for row in rows)
    assigned = {}
    for bundle in bundles:
        labels = Counter(rows[index]['label'] for index in bundle)
        def score(split):
            return sum(((counts[candidate][label] + (labels[label] if candidate == split else 0))
                        - fractions[candidate] * totals[label]) ** 2 / max(totals[label], 1)
                       for candidate in fractions for label in totals)
        split = min(fractions, key=lambda candidate: (score(candidate), sum(counts[candidate].values())))
        counts[split].update(labels)
        for index in bundle: assigned[index] = split
    # Tiny datasets cannot always populate every split while keeping groups intact.
    if not any(value == 'train' for value in assigned.values()) or not any(value == 'validation' for value in assigned.values()):
        raise ValueError('Too few independent capture or duplicate groups for both training and validation')
    missing = [(split, label) for split in ('train', 'validation') for label in totals if counts[split][label] == 0]
    if missing:
        raise ValueError(f'Cannot represent every class in training and validation without group leakage: {missing}')
    output_rows = []
    for index, row in enumerate(rows):
        source = library_path(folder) / row['label'] / (row['image_id'] + '.png')
        split = assigned[index]
        target = folder / 'data' / split / row['label'] / (row['image_id'] + '_' + row['sha256'][:12] + '.png')
        target.parent.mkdir(parents=True, exist_ok=True)
        try: os.link(source, target)
        except OSError: shutil.copy2(source, target)
        output_rows.append({'image_id': row['image_id'], 'source_image_id': row['image_id'],
                            'label': row['label'], 'split': split, 'group': find(index),
                            'sha256': row['sha256'], 'path': target.relative_to(folder).as_posix()})
    manifest = folder / 'split_manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader(); writer.writerows(output_rows)
    split_id = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    (folder / 'split_config.json').write_text(json.dumps({'seed': seed, 'fractions': fractions,
        'split_id': split_id, 'grouping': 'capture group, exact checksum, reviewed duplicate pairs, or 8x8 average-hash distance <= 4 with 96px grayscale SSIM >= 0.88'}, indent=2), encoding='utf-8')
    update_profile(folder, split_id=split_id)
    return {'split_id': split_id, 'counts': {name: dict(value) for name, value in counts.items()},
            'groups': len(bundles), 'manifest': str(manifest)}


def refresh_split_manifest(folder: Path) -> None:
    manifest = folder / 'split_manifest.csv'
    if not manifest.exists(): return
    with manifest.open(newline='', encoding='utf-8') as handle:
        prior = {row['image_id']: row for row in csv.DictReader(handle)}
    current = {row['image_id']: row for row in read_manifest(folder)}
    rows = []
    for split in ('train', 'validation', 'test'):
        for path in (folder / 'data' / split).rglob('*.png'):
            image_id = path.stem.split('_', 1)[0]
            if image_id not in current or current[image_id]['reviewed'] != 'true': continue
            row = current[image_id]
            rows.append({'image_id': image_id, 'source_image_id': image_id, 'label': row['label'],
                         'split': split, 'group': prior.get(image_id, {}).get('group', ''),
                         'sha256': row['sha256'], 'path': path.relative_to(folder).as_posix()})
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image_id', 'source_image_id', 'label', 'split', 'group', 'sha256', 'path'])
        writer.writeheader(); writer.writerows(rows)
