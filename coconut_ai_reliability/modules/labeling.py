from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath
import csv
import hashlib
import json
import os
import shutil
import uuid
import numpy as np
from PIL import Image
from .preprocessing import read_image

FIELDS = ['image_id','original_name','label','sha256','source','reviewed','created_utc','updated_utc',
          'width','height','source_group','dataset_version']
EXTENSIONS = {'.jpg','.jpeg','.png'}


@dataclass
class LabelImage:
    name: str
    image: np.ndarray
    sha256: str
    inferred_label: str | None
    source: str
    source_group: str | None = None


def _safe_name(name: str) -> str:
    return name.replace('\\','/')


def infer_folder_label(name: str, classes: list[str]) -> str | None:
    parts = PurePosixPath(_safe_name(name)).parts[:-1]
    matches = [name for name in classes if name in parts]
    return matches[0] if len(matches)==1 else None


def unpack_uploads(files: list, classes: list[str], source: str) -> tuple[list[LabelImage],list[dict]]:
    from zipfile import ZipFile, BadZipFile
    images=[]; errors=[]; seen=set()
    def add(name: str, payload: bytes):
        try:
            image=read_image(payload)
            digest=hashlib.sha256(image.tobytes()).hexdigest()
            if digest in seen:
                errors.append({'file':name,'reason':'Duplicate image in this upload'}); return
            seen.add(digest)
            parents=PurePosixPath(_safe_name(name)).parts[:-1]
            group=next((part for part in reversed(parents) if part not in classes),None)
            images.append(LabelImage(_safe_name(name),image,digest,infer_folder_label(name,classes),source,group))
        except Exception as exc:
            errors.append({'file':name,'reason':str(exc)})
    for file in files:
        name=_safe_name(file.name); payload=file.getvalue()
        if name.lower().endswith('.zip'):
            try:
                with ZipFile(BytesIO(payload)) as archive:
                    members=archive.infolist()
                    if len(members)>50000 or sum(member.file_size for member in members)>10*1024**3:
                        raise ValueError('ZIP has too many entries or expands beyond 10 GB')
                    for member in members:
                        if member.is_dir(): continue
                        inner=_safe_name(member.filename); suffix=Path(inner).suffix.lower()
                        if suffix not in EXTENSIONS:
                            errors.append({'file':inner,'reason':'Unsupported file type'}); continue
                        parts=PurePosixPath(inner).parts
                        if '..' in parts or PurePosixPath(inner).is_absolute() or ':' in inner or member.file_size>40_000_000 or (member.compress_size and member.file_size/member.compress_size>200):
                            errors.append({'file':inner,'reason':'Unsafe path or file exceeds 40 MB'}); continue
                        add(inner,archive.read(member))
            except (BadZipFile,OSError,ValueError) as exc:
                errors.append({'file':name,'reason':f'Invalid ZIP: {exc}'})
        elif Path(name).suffix.lower() in EXTENSIONS:
            add(name,payload)
        else: errors.append({'file':name,'reason':'Unsupported file type'})
    return images,errors


def library_path(root: Path) -> Path:
    return root/'datasets'/'labelled'


def read_manifest(root: Path) -> list[dict]:
    path=library_path(root)/'manifest.csv'
    if not path.exists(): return []
    with path.open('r',encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    return [{key:row.get(key,'') for key in FIELDS} for row in rows]


def _write_manifest(root: Path, rows: list[dict]) -> None:
    path=library_path(root)/'manifest.csv'; path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
    os.replace(temp,path)


def _image_path(root: Path, label: str | None, image_id: str) -> Path:
    return library_path(root)/(label or 'Unlabelled')/(image_id+'.png')


def _move_active_split(root: Path, image_id: str, new_label: str | None, classes: list[str]) -> list[str]:
    affected=[]
    for split in ('train','validation','test'):
        for cls in [*classes,'Unlabelled']:
            old_dir=root/'data'/split/cls
            for old in old_dir.glob(image_id+'_*.png'):
                target=root/'data'/split/(new_label or 'Unlabelled')/old.name
                if target==old: continue
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists(): raise FileExistsError(f'Active split target exists: {target}')
                old.replace(target)
                affected.append(split)
    return affected


def _flag_reassessment(root: Path, changes: list[dict]) -> None:
    if not changes: return
    path=root/'results'/'label_changes.jsonl'; path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as output:
        for item in changes: output.write(json.dumps(item,ensure_ascii=False)+'\n')
    (root/'results'/'REEVALUATION_REQUIRED.json').write_text(json.dumps({'required':True,'updated_utc':datetime.now(timezone.utc).isoformat(),
        'affected_image_ids':[item['image_id'] for item in changes], 'reason':'Labels changed after a dataset split or prior experiment; review trained models and rerun affected evaluations.'},indent=2),encoding='utf-8')


def save_labels(root: Path, images: list[LabelImage], assignments: dict[str,str | None], classes: list[str],
                confirm_overwrite: bool = False) -> dict:
    rows=read_manifest(root); by_hash={row['sha256']:row for row in rows}; changes=[]; saved=0; updated=0
    for item in images:
        label=assignments.get(item.sha256)
        if label not in classes and label is not None: raise ValueError(f'Invalid disease label: {label}')
        existing=by_hash.get(item.sha256)
        if existing and (existing['label'] or None)!=label and not confirm_overwrite:
            raise ValueError(f'Confirm overwrite of existing label for {item.name}')
    for item in images:
        label=assignments.get(item.sha256)
        existing=by_hash.get(item.sha256)
        now=datetime.now(timezone.utc).isoformat()
        if existing:
            previous=existing['label'] or None
            if previous!=label:
                old_path=_image_path(root,previous,existing['image_id'])
                new_path=_image_path(root,label,existing['image_id']); new_path.parent.mkdir(parents=True,exist_ok=True)
                if old_path.exists(): old_path.replace(new_path)
                affected=_move_active_split(root,existing['image_id'],label,classes)
                changes.append({'image_id':existing['image_id'],'old_label':previous,'new_label':label,'affected_splits':affected,'updated_utc':now})
                existing['label']=label or ''; existing['updated_utc']=now; updated+=1
            existing['reviewed']='true'
        else:
            image_id=uuid.uuid4().hex
            path=_image_path(root,label,image_id); path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(item.image).save(path)
            version = json.loads((root/'profile.json').read_text(encoding='utf-8'))['version'] + 1 if (root/'profile.json').exists() else 1
            row={'image_id':image_id,'original_name':item.name,'label':label or '', 'sha256':item.sha256,'source':item.source,
                 'reviewed':'true','created_utc':now,'updated_utc':now,'width':item.image.shape[1],
                 'height':item.image.shape[0], 'source_group':item.source_group or '', 'dataset_version':version}
            rows.append(row); by_hash[item.sha256]=row; saved+=1
    _write_manifest(root,rows)
    _flag_reassessment(root,changes)
    if (root/'split_manifest.csv').exists():
        from .studio_split import refresh_split_manifest
        refresh_split_manifest(root)
    return {'saved':saved,'updated':updated,'total':len(rows),'affected_splits':sorted(set(s for change in changes for s in change['affected_splits']))}


def edit_saved_labels(root: Path, edits: dict[str,str | None], classes: list[str], confirm_overwrite: bool) -> dict:
    rows=read_manifest(root); by_id={row['image_id']:row for row in rows}; changes=[]
    for image_id,label in edits.items():
        if image_id not in by_id: raise ValueError(f'Unknown image ID: {image_id}')
        if label not in classes and label is not None: raise ValueError(f'Invalid disease label: {label}')
        if (by_id[image_id]['label'] or None)!=label and not confirm_overwrite:
            raise ValueError('Confirm overwrite of saved labels')
    for image_id,label in edits.items():
        row=by_id[image_id]; previous=row['label'] or None
        if previous==label: continue
        old=_image_path(root,previous,image_id); new=_image_path(root,label,image_id)
        new.parent.mkdir(parents=True,exist_ok=True)
        if old.exists(): old.replace(new)
        affected=_move_active_split(root,image_id,label,classes)
        now=datetime.now(timezone.utc).isoformat()
        row['label']=label or ''; row['reviewed']='true'; row['updated_utc']=now
        changes.append({'image_id':image_id,'old_label':previous,'new_label':label,'affected_splits':affected,'updated_utc':now})
    _write_manifest(root,rows); _flag_reassessment(root,changes)
    if (root/'split_manifest.csv').exists():
        from .studio_split import refresh_split_manifest
        refresh_split_manifest(root)
    return {'updated':len(changes),'affected_splits':sorted(set(s for change in changes for s in change['affected_splits']))}


def set_verification(root: Path, image_ids: list[str], verified: bool) -> int:
    rows=read_manifest(root); selected=set(image_ids); found=set(); changes=[]
    for row in rows:
        if row['image_id'] not in selected: continue
        found.add(row['image_id'])
        if row['reviewed']==str(verified).lower(): continue
        row['reviewed']=str(verified).lower(); row['updated_utc']=datetime.now(timezone.utc).isoformat()
        affected=[]
        if not verified:
            for split in ('train','validation','test'):
                for path in (root/'data'/split).rglob(row['image_id']+'_*.png') if (root/'data'/split).exists() else []:
                    path.unlink(); affected.append(split)
        changes.append({'image_id':row['image_id'],'old_label':row['label'],'new_label':row['label'],
                        'affected_splits':affected,'updated_utc':row['updated_utc'],'action':'verification_changed'})
    if found!=selected: raise ValueError('Unknown image ID in selection')
    split_manifest=root/'split_manifest.csv'
    if not verified and split_manifest.exists():
        with split_manifest.open(newline='',encoding='utf-8') as handle:
            reader=csv.DictReader(handle); fields=reader.fieldnames; remaining=[item for item in reader if item['image_id'] not in selected]
        with split_manifest.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fields); writer.writeheader(); writer.writerows(remaining)
    _write_manifest(root,rows); _flag_reassessment(root,changes)
    if split_manifest.exists():
        from .studio_split import refresh_split_manifest
        refresh_split_manifest(root)
    if (root/'profile.json').exists():
        from .studio import update_profile
        update_profile(root)
    return len(changes)


def add_labelled_to_training(root: Path, classes: list[str]) -> dict:
    """Add reviewed labelled library images to train, leaving validation/test untouched."""
    from .dataset import samples
    rows=[r for r in read_manifest(root) if r['label'] in classes and r['reviewed']=='true']
    if not rows: return {'added':0,'already_present':0,'duplicate_rejected':0}
    existing_hashes=set()
    present_ids=set()
    heldout_fingerprints=[]
    for split in ('train','validation','test'):
        for path,_ in samples(root/'data',split,[*classes,'Unlabelled']):
            stem=path.stem
            present_ids.add(stem.split('_',1)[0])
            image=read_image(path)
            existing_hashes.add(hashlib.sha256(image.tobytes()).hexdigest())
            if split!='train':
                gray=np.asarray(Image.fromarray(image).convert('L').resize((8,8)),dtype=float)
                heldout_fingerprints.append(int(''.join('1' if x>gray.mean() else '0' for x in gray.flat),2))
    added=0; already=0; duplicates=0; changes=[]
    for row in rows:
        image_id=row['image_id']
        if image_id in present_ids:
            already+=1; continue
        if row['sha256'] in existing_hashes:
            duplicates+=1; continue
        source=_image_path(root,row['label'],image_id)
        if not source.is_file(): raise FileNotFoundError(f'Library image missing: {source}')
        image=read_image(source)
        gray=np.asarray(Image.fromarray(image).convert('L').resize((8,8)),dtype=float)
        fingerprint=int(''.join('1' if x>gray.mean() else '0' for x in gray.flat),2)
        if any((fingerprint^other).bit_count()<=4 for other in heldout_fingerprints):
            duplicates+=1; continue
        target=root/'data'/'train'/row['label']/(image_id+'_'+row['sha256'][:12]+'.png')
        target.parent.mkdir(parents=True,exist_ok=True)
        try: os.link(source,target)
        except OSError: shutil.copy2(source,target)
        existing_hashes.add(row['sha256']); added+=1
        changes.append({'image_id':image_id,'old_label':None,'new_label':row['label'],'affected_splits':['train'],
                        'updated_utc':datetime.now(timezone.utc).isoformat(),'action':'added_to_training'})
    _flag_reassessment(root,changes)
    return {'added':added,'already_present':already,'duplicate_rejected':duplicates}
