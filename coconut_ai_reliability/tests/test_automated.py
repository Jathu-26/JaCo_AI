from io import BytesIO
from zipfile import ZipFile
import numpy as np
from PIL import Image
from modules.automated import collect_uploads, class_metrics, aggregate


class Upload:
    def __init__(self, name, data): self.name, self.data = name, data
    def getvalue(self): return self.data


def png(value):
    buffer=BytesIO(); Image.fromarray(np.full((12,12,3),value,dtype=np.uint8)).save(buffer,format='PNG'); return buffer.getvalue()


def test_zip_labels_duplicates_and_corrupt_files():
    buffer=BytesIO()
    with ZipFile(buffer,'w') as z:
        z.writestr('Bud Rot/a.png',png(30))
        z.writestr('Bud Rot/copy.png',png(30))
        z.writestr('Leaf Rot/b.png',png(100))
        z.writestr('Leaf Rot/bad.png',b'not an image')
    images,failures=collect_uploads([Upload('data.zip',buffer.getvalue())],['Bud Rot','Leaf Rot'])
    assert len(images)==2 and {x.label for x in images}=={0,1}
    assert len(failures)==2


def test_unlabelled_summary_disables_accuracy():
    rows=[{'true_index':None,'pred_index':0,'h1':[],'h2':[]}]
    assert class_metrics(rows,['Bud Rot','Leaf Rot']) is None
    assert aggregate(rows,['Bud Rot','Leaf Rot'])['h3'] is None
