from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from modules.batch_processing import archive, create_run, process, status


class Upload(BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


def image_bytes():
    buffer = BytesIO()
    Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(buffer, format='PNG')
    return buffer.getvalue()


def settings(split='test'):
    return {'operations': ['noise', 'blur', 'brightness'],
            'levels': {'mild': {'noise': 5, 'blur': 1, 'brightness': .8},
                       'severe': {'noise': 20, 'blur': 3, 'brightness': 1.2}},
            'seed': 42, 'split': split, 'background_mode': 'color',
            'background_color': '#112233'}


def test_zip_safety_and_reproducible_outputs(tmp_path):
    source = image_bytes()
    dataset = BytesIO()
    with ZipFile(dataset, 'w') as archive_file:
        archive_file.writestr('Disease A/sub/image.png', source)
        archive_file.writestr('../escape.png', source)
    run = create_run(tmp_path, [Upload('dataset.zip', dataset.getvalue())], settings(), ['Disease A'])
    process(run)
    first = (run / 'outputs/noise/mild/Disease A/sub/image.png').read_bytes()
    assert status(run)['completed'] == 6
    assert status(run)['folder_count'] == 2
    assert status(run)['warnings']
    assert not (tmp_path / 'escape.png').exists()
    process(run)  # Resuming does not regenerate completed output.
    assert first == (run / 'outputs/noise/mild/Disease A/sub/image.png').read_bytes()
    assert archive(run, 'noise').is_file()


def test_source_cannot_cross_splits(tmp_path):
    source = image_bytes()
    create_run(tmp_path, [Upload('Disease A/image.png', source)], settings('train'), ['Disease A'])
    with pytest.raises(ValueError, match='already belongs'):
        create_run(tmp_path, [Upload('Disease A/image.png', source)], settings('test'), ['Disease A'])
