"""Versioned dataset profiles, independent of the legacy five-class workspace."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import shutil
import uuid
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import re
import numpy as np
from PIL import Image

DEFAULT_CLASSES = ['Healthy — No Disease', 'Bud Rot', 'Bud Root Dropping',
                   'Gray Leaf Spot', 'Leaf Rot', 'Stem Bleeding']


def _valid_class(value: str) -> bool:
    return bool(value and value not in ('.', '..') and value == value.strip(' .')
                and not re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
                and value.upper() not in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),
                                          *(f'LPT{i}' for i in range(1,10))})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def profiles(root: Path) -> list[Path]:
    folder = root / 'dataset_studio'
    return sorted((p for p in folder.iterdir() if (p / 'profile.json').is_file()),
                  key=lambda p: p.stat().st_mtime, reverse=True) if folder.exists() else []


def read_profile(folder: Path) -> dict:
    return json.loads((folder / 'profile.json').read_text(encoding='utf-8'))


def _save(folder: Path, profile: dict) -> None:
    target = folder / 'profile.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target)
    (folder / 'class_mapping.json').write_text(json.dumps(
        {name: index for index, name in enumerate(profile['classes'])}, ensure_ascii=False, indent=2), encoding='utf-8')
    snapshot = folder / 'versions' / f"v{profile['version']:04d}"
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in ('profile.json', 'class_mapping.json', 'split_manifest.csv'):
        path = folder / name
        if path.exists(): shutil.copy2(path, snapshot / name)
    library = folder / 'datasets' / 'labelled'
    if library.exists():
        for path in library.rglob('*'):
            if path.is_file():
                target = snapshot / 'labelled' / path.relative_to(library)
                target.parent.mkdir(parents=True, exist_ok=True)
                try: os.link(path, target)
                except OSError: shutil.copy2(path, target)


def create_profile(root: Path, name: str, classes: list[str] | None = None) -> Path:
    name = name.strip()
    if not name or len(name) > 100:
        raise ValueError('Give the dataset a name of up to 100 characters')
    classes = DEFAULT_CLASSES.copy() if classes is None else classes
    if len(classes) < 2 or len({item.casefold() for item in classes}) != len(classes) or any(not _valid_class(item) for item in classes):
        raise ValueError('A dataset needs at least two unique classes')
    folder = root / 'dataset_studio' / uuid.uuid4().hex
    folder.mkdir(parents=True)
    profile = {'id': folder.name, 'name': name, 'classes': classes, 'version': 1,
               'created_utc': _now(), 'updated_utc': _now(), 'split_id': None}
    _save(folder, profile)
    return folder


def update_profile(folder: Path, *, name: str | None = None, classes: list[str] | None = None,
                   split_id: str | None = None) -> dict:
    profile = read_profile(folder)
    if name is not None:
        name = name.strip()
        if not name: raise ValueError('Dataset name cannot be empty')
        profile['name'] = name
    if classes is not None:
        clean = [item.strip() for item in classes]
        if len(clean) < 2 or any(not _valid_class(item) for item in clean):
            raise ValueError('Use at least two valid class names')
        if len({item.casefold() for item in clean}) != len(clean):
            raise ValueError('Class names must be unique')
        profile['classes'] = clean
    if split_id is not None:
        profile['split_id'] = split_id
    profile['version'] += 1
    profile['updated_utc'] = _now()
    _save(folder, profile)
    return profile


def active_config(base: dict, folder: Path | None) -> dict:
    if folder is None:
        return base
    profile = read_profile(folder)
    config = {**base, 'classes': profile['classes'], 'dataset_id': profile['id'],
              'dataset_version': profile['version'], 'split_id': profile['split_id'] or 'unsplit',
              'models': {name: str(folder / 'models' / f'{name}.pth') for name in (*base['models'], 'jaco_cnn')}}
    return config


def rename_class(folder: Path, old: str, new: str) -> None:
    from .labeling import read_manifest, _write_manifest, library_path, _flag_reassessment
    profile = read_profile(folder)
    new = new.strip()
    if old not in profile['classes'] or not _valid_class(new) or new.casefold() in {item.casefold() for item in profile['classes']}:
        raise ValueError('Choose an existing class and a unique valid new name')
    for base in (library_path(folder), *(folder / 'data' / part for part in ('train', 'validation', 'test'))):
        old_path, new_path = base / old, base / new
        if new_path.exists(): raise FileExistsError(f'Class folder already exists: {new_path}')
        if old_path.exists(): old_path.rename(new_path)
    rows = read_manifest(folder)
    changed = []
    for row in rows:
        if row['label'] == old:
            row['label'] = new
            row['updated_utc'] = _now()
            changed.append({'image_id': row['image_id'], 'old_label': old, 'new_label': new,
                            'affected_splits': ['train', 'validation', 'test'], 'updated_utc': row['updated_utc']})
    _write_manifest(folder, rows)
    from .studio_split import refresh_split_manifest
    refresh_split_manifest(folder)
    _flag_reassessment(folder, changed)
    update_profile(folder, classes=[new if item == old else item for item in profile['classes']])


def delete_image(folder: Path, image_id: str) -> None:
    from .labeling import read_manifest, _write_manifest, library_path, _flag_reassessment
    rows = read_manifest(folder)
    matches = [row for row in rows if row['image_id'] == image_id]
    if len(matches) != 1: raise ValueError('Unknown image ID')
    row = matches[0]
    affected = []
    for split in ('train', 'validation', 'test'):
        for path in (folder / 'data' / split).rglob(image_id + '_*') if (folder / 'data' / split).exists() else []:
            if path.is_file(): path.unlink(); affected.append(split)
    path = library_path(folder) / (row['label'] or 'Unlabelled') / (image_id + '.png')
    path.unlink(missing_ok=True)
    _write_manifest(folder, [item for item in rows if item['image_id'] != image_id])
    from .studio_split import refresh_split_manifest
    refresh_split_manifest(folder)
    _flag_reassessment(folder, [{'image_id': image_id, 'old_label': row['label'], 'new_label': None,
                                'affected_splits': affected, 'updated_utc': _now(), 'action': 'deleted'}])
    if (folder / 'profile.json').exists(): update_profile(folder)


def edit_image(folder: Path, image_id: str, rotation: int = 0, crop_percent: int = 0) -> None:
    from .labeling import read_manifest, _write_manifest, library_path, _flag_reassessment
    if rotation not in (0, 90, 180, 270) or not 0 <= crop_percent <= 40:
        raise ValueError('Invalid rotation or crop')
    rows = read_manifest(folder)
    matches = [row for row in rows if row['image_id'] == image_id]
    if len(matches) != 1: raise ValueError('Unknown image ID')
    row = matches[0]
    path = library_path(folder) / (row['label'] or 'Unlabelled') / (image_id + '.png')
    with Image.open(path) as source:
        image = source.convert('RGB').rotate(rotation, expand=True)
        if crop_percent:
            x = round(image.width * crop_percent / 200)
            y = round(image.height * crop_percent / 200)
            image = image.crop((x, y, image.width - x, image.height - y))
        if min(image.size) < 8: raise ValueError('Edited image is too small')
        array = np.asarray(image)
        new_hash = hashlib.sha256(array.tobytes()).hexdigest()
        temporary = path.with_suffix('.tmp.png')
        image.save(temporary)
    temporary.replace(path)
    row.update(sha256=new_hash, width=str(image.width), height=str(image.height),
               updated_utc=_now(), dataset_version=str(read_profile(folder)['version'] + 1))
    affected = []
    for split in ('train', 'validation', 'test'):
        for old in (folder / 'data' / split).rglob(image_id + '_*.png') if (folder / 'data' / split).exists() else []:
            target = old.with_name(image_id + '_' + new_hash[:12] + '.png')
            shutil.copy2(path, target)
            if old != target: old.unlink()
            affected.append(split)
    _write_manifest(folder, rows)
    from .studio_split import refresh_split_manifest
    refresh_split_manifest(folder)
    _flag_reassessment(folder, [{'image_id': image_id, 'old_label': row['label'], 'new_label': row['label'],
                                'affected_splits': affected, 'updated_utc': _now(), 'action': 'edited'}])
    update_profile(folder)


def export_dataset(folder: Path) -> Path:
    from .labeling import library_path
    output = folder / 'dataset_export.zip'
    with ZipFile(output, 'w', ZIP_DEFLATED, allowZip64=True) as archive:
        for path in library_path(folder).rglob('*'):
            if path.is_file(): archive.write(path, path.relative_to(library_path(folder)).as_posix())
        for name in ('profile.json', 'class_mapping.json'):
            archive.write(folder / name, name)
    return output


def inspect_library(folder: Path) -> list[dict]:
    from .labeling import read_manifest, library_path
    rows = read_manifest(folder)
    issues = []
    valid = []
    for row in rows:
        path = library_path(folder) / (row['label'] or 'Unlabelled') / (row['image_id'] + '.png')
        try:
            with Image.open(path) as source:
                source.verify()
            with Image.open(path) as source:
                image = source.convert('RGB')
                digest = hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
                gray = np.asarray(image.convert('L').resize((8, 8)), dtype=np.float32)
                perceptual = int(''.join('1' if value > gray.mean() else '0' for value in gray.flat), 2)
            if digest != row['sha256']:
                issues.append({'image_id': row['image_id'], 'kind': 'checksum mismatch', 'related_id': ''})
            for prior_id, prior_digest, prior_phash in valid:
                if digest == prior_digest:
                    issues.append({'image_id': row['image_id'], 'kind': 'exact duplicate', 'related_id': prior_id})
                elif (perceptual ^ prior_phash).bit_count() <= 4:
                    issues.append({'image_id': row['image_id'], 'kind': 'near duplicate', 'related_id': prior_id})
            valid.append((row['image_id'], digest, perceptual))
        except (OSError, ValueError) as exc:
            issues.append({'image_id': row['image_id'], 'kind': 'corrupt or missing', 'related_id': str(exc)})
    return issues
