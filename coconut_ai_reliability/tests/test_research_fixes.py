from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from automated_dashboard import _artifacts_zip
from modules.automated import collect_uploads
from modules.audit_store import load_run, save_run
from modules.duplicate_review import scan, set_decision, blockers, rebuild_profile


def test_duplicate_review_decisions_and_source_protection(tmp_path):
    rng = np.random.default_rng(13)
    original = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    first = tmp_path / 'data' / 'train' / 'Bud Rot' / 'first.png'
    second = tmp_path / 'data' / 'test' / 'Bud Rot' / 'second.png'
    first.parent.mkdir(parents=True); second.parent.mkdir(parents=True)
    Image.fromarray(original).save(first)
    Image.fromarray(original).save(second)
    report = scan(tmp_path, ['Bud Rot'])
    assert len(report['items']) == 1
    item = report['items'][0]
    assert item['exact'] and item['status'] == 'confirmed'
    assert len(blockers(tmp_path, ['Bud Rot'])) == 1
    try:
        set_decision(tmp_path, item['pair_id'], 'rejected')
    except ValueError:
        pass
    else:
        raise AssertionError('Exact duplicate was rejected')


def test_audit_store_and_export_preserve_same_named_class_images(tmp_path):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    images = {'Bud Rot/leaf.png':image, 'Stem Bleeding/leaf.png':image}
    run = {'run_id':'a'*32, 'models':{}, 'array':np.array([[.2,.8]],dtype=np.float32)}
    save_run(tmp_path, run, images)
    restored, restored_images = load_run(tmp_path, run['run_id'])
    assert np.array_equal(restored['array'],run['array'])
    assert set(restored_images)==set(images)
    export_run = {'models':{},'timestamp_utc':'now','split_id':'synthetic','seed':1,'config':{},'uploaded':2,
                  'tested':0,'failures':[],'duration_seconds':0}
    with ZipFile(BytesIO(_artifacts_zip(export_run,images))) as archive:
        originals=[name for name in archive.namelist() if name.startswith('originals/')]
        assert len(originals)==2 and len(set(originals))==2
        assert any('Bud Rot/' in name for name in originals)
        assert any('Stem Bleeding/' in name for name in originals)


def test_rebuilt_split_groups_confirmed_duplicates_without_changing_sources(tmp_path):
    classes=['Healthy','Bud Rot']
    originals={}
    for label_index,label in enumerate(classes):
        for index,split in enumerate(('train','train','validation','test','test')):
            image=np.random.default_rng(label_index*100+index).integers(0,256,(48,48,3),dtype=np.uint8)
            if label_index==0 and index==4:
                image=np.random.default_rng(0).integers(0,256,(48,48,3),dtype=np.uint8)
            path=tmp_path/'data'/split/label/f'{label_index}_{index}.png'
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(image).save(path)
            originals[str(path.relative_to(tmp_path))]=path.read_bytes()
    folder,summary=rebuild_profile(tmp_path,classes,'Reviewed synthetic',seed=5)
    import csv
    with (folder/'split_manifest.csv').open(newline='',encoding='utf-8') as stream:
        split_rows=list(csv.DictReader(stream))
    from modules.labeling import read_manifest
    source={row['image_id']:row['original_name'] for row in read_manifest(folder)}
    locations={source[row['image_id']]:row['split'] for row in split_rows}
    assert locations['data/train/Healthy/0_0.png']==locations['data/test/Healthy/0_4.png']
    assert all((tmp_path/path).read_bytes()==content for path,content in originals.items())


def test_audit_uploads_keep_distinct_images_with_same_filename():
    class Upload(BytesIO):
        def __init__(self,name,data):
            super().__init__(data); self.name=name
        def getvalue(self): return super().getvalue()
    uploads=[]
    for seed in (1,2):
        image=np.random.default_rng(seed).integers(0,256,(32,32,3),dtype=np.uint8)
        buffer=BytesIO();Image.fromarray(image).save(buffer,format='PNG')
        uploads.append(Upload('Bud Rot/leaf.png',buffer.getvalue()))
    images,errors=collect_uploads(uploads,['Bud Rot'])
    assert not errors and len(images)==2
    assert len({item.image_id for item in images})==2
