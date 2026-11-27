"""Disk-backed, resumable image transformations for the Streamlit workspace."""
from __future__ import annotations

import csv
import hashlib
import json
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile

import numpy as np
from PIL import Image

from .background_analysis import binary_mask
from .image_tools import foreground_mask, replace_background
from .preprocessing import read_image
from .robustness import corrupt

EXTENSIONS = {'.png', '.jpg', '.jpeg'}
OPERATIONS = ('noise', 'blur', 'brightness', 'foreground', 'background', 'background_replaced')
MANIFEST_FIELDS = ('image_id', 'source_image_id', 'source_path', 'label', 'split', 'operation',
                   'severity', 'parameter', 'seed', 'output_path', 'mask_path', 'status', 'error')
_LOCK = threading.Lock()
_WORKERS: dict[str, threading.Thread] = {}


def safe_name(name: str) -> str:
    """Accept relative POSIX paths only; never trust ZIP or browser supplied paths."""
    if '\\' in name or '\x00' in name or name.startswith('/') or ':' in name:
        raise ValueError('Unsafe file path')
    path = PurePosixPath(name)
    if not name or any(part in ('', '.', '..') for part in path.parts) or path.is_absolute():
        raise ValueError('Unsafe file path')
    return str(path)


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def _status(run: Path, **updates) -> dict:
    with _LOCK:
        path = run / 'status.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data.update(updates)
        _atomic_json(path, data)
        return data


def status(run: Path) -> dict:
    return json.loads((run / 'status.json').read_text(encoding='utf-8'))


def _source_rows(run: Path) -> list[dict]:
    return json.loads((run / 'sources.json').read_text(encoding='utf-8'))


def _inspect_and_copy(data: bytes, target: Path) -> None:
    read_image(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def create_run(root: Path, files: list, config: dict, classes: list[str], masks: list | None = None,
               background: bytes | None = None, local_folder: Path | None = None) -> Path:
    """Stage originals once, preserving paths. Invalid inputs are logged, never extracted."""
    run = root / 'generated_datasets' / uuid.uuid4().hex
    run.mkdir(parents=True)
    rows, warnings, seen = [], [], set()
    count_bytes = 0
    studio_sources = {}
    split_manifest = root / 'split_manifest.csv'
    if split_manifest.exists():
        with split_manifest.open(newline='', encoding='utf-8') as handle:
            for item in csv.DictReader(handle):
                studio_sources[item['path']] = item

    def add(name: str, data: bytes):
        nonlocal count_bytes
        try:
            name = safe_name(name)
            if Path(name).suffix.lower() not in EXTENSIONS:
                warnings.append(f'{name}: unsupported file type')
                return
            if name.casefold() in seen:
                warnings.append(f'{name}: duplicate path')
                return
            target = run / 'originals' / Path(*PurePosixPath(name).parts)
            _inspect_and_copy(data, target)
            seen.add(name.casefold())
            count_bytes += len(data)
            labels = [label for label in classes if label in PurePosixPath(name).parts]
            studio_row = studio_sources.get(f"data/{config.get('split', 'test')}/{name}") if config.get('studio_source') else None
            rows.append({'image_id': name, 'source_image_id': studio_row['source_image_id'] if studio_row else hashlib.sha256(data).hexdigest(),
                         'label': studio_row['label'] if studio_row else labels[0] if len(labels) == 1 else None, 'size': len(data)})
        except (ValueError, OSError) as exc:
            warnings.append(f'{name}: {exc}')

    for file in files or []:
        name = file.name.replace('\\', '/')
        if name.lower().endswith('.zip'):
            try:
                with ZipFile(file) as archive:
                    members = archive.infolist()
                    if len(members) > 50000:
                        raise ValueError('ZIP contains too many entries')
                    if sum(m.file_size for m in members) > 10 * 1024**3:
                        raise ValueError('ZIP expands beyond 10 GB')
                    for member in members:
                        if member.is_dir():
                            continue
                        try:
                            member_name = safe_name(member.filename)
                            if member.file_size > 100 * 1024**2 or member.compress_size == 0 and member.file_size:
                                raise ValueError('File exceeds 100 MB or has invalid compression')
                            if member.compress_size and member.file_size / member.compress_size > 200:
                                raise ValueError('Excessive ZIP compression ratio')
                            if Path(member_name).suffix.lower() in EXTENSIONS:
                                add(member_name, archive.read(member))
                            else:
                                warnings.append(f'{member_name}: unsupported file type')
                        except (ValueError, OSError, BadZipFile) as exc:
                            warnings.append(f'{member.filename}: {exc}')
            except (BadZipFile, OSError, ValueError) as exc:
                warnings.append(f'{name}: invalid ZIP: {exc}')
        else:
            add(name, file.getvalue())

    if local_folder is not None:
        base = local_folder.resolve()
        if not base.is_dir():
            warnings.append(f'{base}: folder does not exist')
        else:
            for path in sorted(base.rglob('*')):
                if path.is_file():
                    if path.is_symlink() or not path.resolve().is_relative_to(base):
                        warnings.append(f'{path}: unsafe symbolic link')
                        continue
                    relative = path.relative_to(base).as_posix()
                    if path.suffix.lower() in EXTENSIONS:
                        try:
                            if path.stat().st_size > 100 * 1024**2:
                                raise ValueError('File exceeds 100 MB')
                            add(relative, path.read_bytes())
                        except (ValueError, OSError) as exc:
                            warnings.append(f'{relative}: {exc}')

    for file in masks or []:
        try:
            name = safe_name(file.name.replace('\\', '/'))
            mask = read_image(file.getvalue())
            target = run / 'masks_supplied' / Path(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(target.with_suffix('.png'))
        except (ValueError, OSError) as exc:
            warnings.append(f'Mask {file.name}: {exc}')
    if background is not None:
        _inspect_and_copy(background, run / 'background.png')
    # A source identity is bound to one split across generated runs.
    for prior in (root / 'generated_datasets').glob('*/sources.json'):
        if prior.parent == run:
            continue
        try:
            prior_split = json.loads((prior.parent / 'config.json').read_text(encoding='utf-8')).get('split', 'test')
            if prior_split != config.get('split', 'test'):
                other_ids = {row['source_image_id'] for row in json.loads(prior.read_text(encoding='utf-8'))}
                if any(row['source_image_id'] in other_ids for row in rows):
                    raise ValueError(f'Source image already belongs to the {prior_split} split in {prior.parent.name}')
        except FileNotFoundError:
            continue
    (run / 'sources.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    (run / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    folders = {str(PurePosixPath(*PurePosixPath(row['image_id']).parts[:depth]))
               for row in rows for depth in range(1, len(PurePosixPath(row['image_id']).parts))}
    _atomic_json(run / 'status.json', {'state': 'ready', 'total_images': len(rows),
                 'folder_count': len(folders),
                 'total_bytes': count_bytes, 'warnings': warnings, 'completed': 0, 'failed': 0, 'failed_images': 0,
                 'expected': len(rows) * sum(len(config['levels']) if op in ('noise', 'blur', 'brightness') else 1
                                             for op in config['operations']), 'current_operation': None,
                 'operation_progress': {}, 'started_at': None, 'logs': []})
    return run


def _mask_for(run: Path, image_id: str, image: np.ndarray) -> np.ndarray:
    relative = Path(*PurePosixPath(image_id).parts).with_suffix('.png')
    candidate = run / 'masks_supplied' / relative
    if not candidate.exists():
        matches = list((run / 'masks_supplied').rglob(relative.name)) if (run / 'masks_supplied').exists() else []
        if len(matches) == 1:
            candidate = matches[0]
    if candidate.exists():
        with Image.open(candidate) as picture:
            return binary_mask(np.asarray(picture.convert('L')), image.shape[:2])
    return foreground_mask(image)


def _output(run: Path, image_id: str, operation: str, severity: str) -> Path:
    source = Path(*PurePosixPath(image_id).parts)
    return run / 'outputs' / operation / severity / source.with_suffix('.png')


def process(run: Path) -> None:
    """Run in a worker thread; status and manifest are durable after every output."""
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    sources = _source_rows(run)
    manifest = run / 'manifest.csv'
    completed_paths = set()
    completed_by_operation: dict[str, int] = {}
    if manifest.exists():
        with manifest.open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                if row['status'] == 'completed' and (run / row['output_path']).is_file():
                    completed_paths.add(row['output_path'])
                    completed_by_operation[row['operation']] = completed_by_operation.get(row['operation'], 0) + 1
    state = status(run)
    began = time.monotonic()
    completed, failed = len(completed_paths), 0
    failed_ids: set[str] = set()
    _status(run, state='running', completed=completed, failed=0, failed_images=0,
            operation_progress=completed_by_operation, started_at=time.time())
    with manifest.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, MANIFEST_FIELDS)
        if handle.tell() == 0:
            writer.writeheader(); handle.flush()
        for source in sources:
            image_id = source['image_id']
            for operation in config['operations']:
                levels = config['levels'] if operation in ('noise', 'blur', 'brightness') else {'original': None}
                for severity, settings in levels.items():
                    if (run / 'cancel.flag').exists():
                        _status(run, state='cancelled', current_operation=None)
                        return
                    path = _output(run, image_id, operation, severity)
                    relative = path.relative_to(run).as_posix()
                    if relative in completed_paths and path.exists():
                        continue
                    parameter = settings.get(operation) if settings else None
                    seed = int.from_bytes(hashlib.sha256(f"{config['seed']}:{source['source_image_id']}:{operation}:{severity}".encode()).digest()[:8], 'big') % (2**32)
                    row = {'image_id': image_id, 'source_image_id': source['source_image_id'],
                           'source_path': f'originals/{image_id}', 'label': source['label'] or '',
                           'split': config.get('split', 'test'), 'operation': operation, 'severity': severity,
                           'parameter': parameter if parameter is not None else '', 'seed': seed,
                           'output_path': relative, 'mask_path': '', 'status': 'completed', 'error': ''}
                    try:
                        image = read_image(run / 'originals' / Path(*PurePosixPath(image_id).parts))
                        if operation in ('noise', 'blur', 'brightness'):
                            result = corrupt(image, operation, float(parameter), seed)
                        else:
                            mask = _mask_for(run, image_id, image)
                            mask_path = run / 'outputs' / 'masks' / Path(*PurePosixPath(image_id).parts).with_suffix('.png')
                            mask_path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
                            row['mask_path'] = mask_path.relative_to(run).as_posix()
                            if operation == 'foreground':
                                result = np.dstack((image, (mask * 255).astype(np.uint8)))
                            elif operation == 'background':
                                # Scientific control: replace foreground with the image-wide per-channel mean.
                                neutral = np.mean(image, axis=(0, 1)).astype(np.uint8)
                                result = np.where(mask[..., None], neutral, image)
                            else:
                                if config['background_mode'] == 'image':
                                    replacement = read_image(run / 'background.png')
                                else:
                                    replacement = tuple(bytes.fromhex(config['background_color'].lstrip('#')))
                                result = replace_background(image, mask, replacement)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(result).save(path)
                        completed += 1
                    except Exception as exc:
                        failed += 1
                        failed_ids.add(image_id)
                        row.update(status='failed', error=str(exc))
                    writer.writerow(row); handle.flush()
                    elapsed = max(time.monotonic() - began, .001)
                    counts = dict(status(run).get('operation_progress', {}))
                    counts[operation] = counts.get(operation, 0) + 1
                    logs = status(run).get('logs', [])[-99:] + [f"{row['status']}: {operation}/{severity}/{image_id} {row['error']}"]
                    done = completed + failed
                    _status(run, completed=completed, failed=failed, failed_images=len(failed_ids), operation_progress=counts,
                            current_operation=operation, speed=done / elapsed,
                            eta_seconds=max(state['expected'] - done, 0) / (done / elapsed), logs=logs)
    _status(run, state='completed', current_operation=None, eta_seconds=0)


def start(run: Path) -> None:
    if is_active(run):
        return
    (run / 'cancel.flag').unlink(missing_ok=True)
    worker = threading.Thread(target=process, args=(run,), daemon=True)
    _WORKERS[str(run)] = worker
    worker.start()


def is_active(run: Path) -> bool:
    worker = _WORKERS.get(str(run))
    return bool(worker and worker.is_alive())


def cancel(run: Path) -> None:
    (run / 'cancel.flag').touch()


def archive(run: Path, operation: str | None = None) -> Path:
    """Build ZIP on disk; users download a single operation or the whole run."""
    target = run / ('all_processed.zip' if operation is None else f'{operation}.zip')
    with ZipFile(target, 'w', ZIP_DEFLATED, allowZip64=True) as output:
        for path in (run / 'outputs').rglob('*'):
            if path.is_file() and (operation is None or path.relative_to(run / 'outputs').parts[0] in (operation, 'masks')):
                output.write(path, path.relative_to(run).as_posix())
        for name in ('manifest.csv', 'config.json', 'sources.json'):
            path = run / name
            if path.exists():
                output.write(path, name)
    return target
