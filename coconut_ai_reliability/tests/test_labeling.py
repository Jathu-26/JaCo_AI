from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from modules.labeling import LabelImage, infer_folder_label, read_manifest, save_labels, edit_saved_labels, add_labelled_to_training, unpack_uploads
from modules.dataset import samples


def image(value):
    return np.full((12,12,3),value,dtype=np.uint8)


def test_persistent_labels_and_split_integrity(tmp_path):
    classes=['Bud Rot','Leaf Rot']
    first=LabelImage('folder/same.png',image(20),'hash_one','Bud Rot','batch')
    second=LabelImage('other/same.png',image(100),'hash_two',None,'individual')
    result=save_labels(tmp_path,[first,second],{'hash_one':'Bud Rot','hash_two':'Leaf Rot'},classes)
    assert result['saved']==2
    rows=read_manifest(tmp_path)
    assert len({r['image_id'] for r in rows})==2
    assert {r['label'] for r in rows}==set(classes)
    added=add_labelled_to_training(tmp_path,classes)
    assert added['added']==2
    selected=next(r for r in rows if r['sha256']=='hash_one')
    original=next((tmp_path/'data'/'train'/'Bud Rot').glob(selected['image_id']+'_*'))
    validation=tmp_path/'data'/'validation'/'Bud Rot'/original.name
    validation.parent.mkdir(parents=True)
    original.replace(validation)
    changed=edit_saved_labels(tmp_path,{selected['image_id']:'Leaf Rot'},classes,True)
    assert changed['affected_splits']==['validation']
    assert len(samples(tmp_path/'data','train',classes))==1
    assert len(samples(tmp_path/'data','validation',classes))==1
    assert not list((tmp_path/'data'/'validation'/'Bud Rot').glob(selected['image_id']+'_*'))
    assert list((tmp_path/'data'/'validation'/'Leaf Rot').glob(selected['image_id']+'_*'))
    assert (tmp_path/'results'/'REEVALUATION_REQUIRED.json').is_file()


def test_folder_name_is_suggestion_only():
    assert infer_folder_label('dataset/Bud Rot/a.png',['Bud Rot','Leaf Rot'])=='Bud Rot'
    assert infer_folder_label('other/a.png',['Bud Rot','Leaf Rot']) is None


def test_zip_validation_and_label_suggestion():
    buffer=BytesIO(); picture=BytesIO(); Image.fromarray(image(30)).save(picture,format='PNG')
    with ZipFile(buffer,'w') as archive:
        archive.writestr('dataset/Bud Rot/a.png',picture.getvalue())
        archive.writestr('dataset/Bud Rot/b.png',b'broken')
        archive.writestr('dataset/notes.txt',b'not an image')
    class Upload:
        name='images.zip'
        def getvalue(self): return buffer.getvalue()
    images,errors=unpack_uploads([Upload()],['Bud Rot','Leaf Rot'],'batch')
    assert len(images)==1 and images[0].inferred_label=='Bud Rot'
    assert len(errors)==2
