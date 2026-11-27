import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from modules.labeling import LabelImage, read_manifest, save_labels
from modules.model_loader import load_model
from modules.prediction import predict
from modules.preprocessing import read_image
from modules.automated import AuditImage, run_image, aggregate
from modules.studio import active_config, create_profile, read_profile
from modules.studio_split import split_studio


PROJECT = Path(__file__).resolve().parents[1]


def test_create_split_train_reload_predict(tmp_path):
    classes = ['Healthy', 'Bud Rot']
    folder = create_profile(tmp_path, 'Coconut trial', classes)
    images, labels = [], {}
    for index in range(20):
        image = np.random.default_rng(index).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        label = classes[index >= 10]
        images.append(LabelImage(f'{label}/plant{index}/image.png', image, digest,
                                 label, 'test', f'plant{index}'))
        labels[digest] = label
    save_labels(folder, images, labels, classes)
    assert len(read_manifest(folder)) == 20
    split = split_studio(folder, seed=17)
    assert all(sum(counts.values()) for counts in split['counts'].values())
    assert read_profile(folder)['split_id'] == split['split_id']
    config = active_config(yaml.safe_load((PROJECT / 'config.yaml').read_text(encoding='utf-8')), folder)
    config['preprocessing']['size'] = 32
    config_file = folder / 'train_config.json'
    config_file.write_text(json.dumps(config), encoding='utf-8')
    run = subprocess.run([sys.executable, str(PROJECT / 'train.py'), '--model', 'jaco_cnn',
                          '--epochs', '1', '--batch-size', '4', '--image-size', '32',
                          '--data-root', str(folder), '--config-file', str(config_file),
                          '--events-file', str(folder / 'events.jsonl'), '--run-dir', str(folder / 'run')],
                         cwd=PROJECT, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr
    resumed = subprocess.run([sys.executable, str(PROJECT / 'train.py'), '--model', 'jaco_cnn',
                              '--epochs', '2', '--batch-size', '4', '--image-size', '32',
                              '--data-root', str(folder), '--config-file', str(config_file),
                              '--events-file', str(folder / 'events.jsonl'), '--run-dir', str(folder / 'run'), '--resume'],
                             cwd=PROJECT, capture_output=True, text=True, timeout=180)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    import torch
    continuation = torch.load(folder / 'run' / 'last_jaco_cnn.pth', map_location='cpu', weights_only=True)
    assert len(continuation['history']) == 2
    model, metadata = load_model('jaco_cnn', config['models']['jaco_cnn'], config)
    assert metadata['classes'] == classes
    assert metadata['split_id'] == split['split_id']
    item = next((folder / 'data' / 'test').rglob('*.png'))
    prediction = predict(model, read_image(item), config, 'cpu')
    assert prediction['class'] in classes
    assert abs(sum(prediction['probabilities']) - 1) < 1e-6
    test_image = read_image(item)
    audit = run_image(model, 'jaco_cnn', AuditImage(item.name, test_image, classes.index(item.parent.name),
        hashlib.sha256(test_image.tobytes()).hexdigest()), config, 'cpu', True, True, True, steps=2)
    assert len(audit['h1']) >= 9
    assert len(audit['h2']) == 3, audit['errors']
    assert audit['h3_decision'] == 'NOT EVALUATED'
    calibrated = run_image(model, 'jaco_cnn', AuditImage(item.name, test_image, classes.index(item.parent.name),
        hashlib.sha256(test_image.tobytes()).hexdigest()), config, 'cpu', False, False, True,
        temperature=1.5)
    assert calibrated['h3_decision'] in ('Accepted', 'Referred for Expert Review')
    assert calibrated['calibrated_confidence'] is not None
    assert len(aggregate([calibrated],classes,temperature=1.5)['h3_corruption']) == 9
    summary = aggregate([audit], classes, temperature=1.0)
    assert summary['h3'] is not None
