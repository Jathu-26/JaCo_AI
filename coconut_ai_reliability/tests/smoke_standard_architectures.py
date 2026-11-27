"""One-epoch CPU smoke run for both standard training architectures."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import yaml

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from modules.model_loader import load_model
from modules.prediction import predict
from modules.preprocessing import read_image
from modules.gradcam_analysis import heatmaps

def main() -> None:
    with TemporaryDirectory(prefix='jaco_training_smoke_',dir=PROJECT) as temporary:
        root=Path(temporary)
        config=yaml.safe_load((PROJECT/'config.yaml').read_text(encoding='utf-8'))
        config['classes']=['Healthy','Bud Rot']
        config['dataset_id']='synthetic_smoke'
        config['split_id']='synthetic_smoke_split'
        config['models']={name:str(root/'models'/f'{name}.pth') for name in ('resnet50','efficientnet_b0')}
        config['preprocessing']['size']=32
        config_path=root/'config.json'
        config_path.write_text(json.dumps(config),encoding='utf-8')
        for label_index,label in enumerate(config['classes']):
            for index,split in enumerate(('train','train','validation','test')):
                rng=np.random.default_rng(100*label_index+index)
                image=rng.integers(0,256,(32,32,3),dtype=np.uint8)
                path=root/'data'/split/label/f'{label_index}_{index}.png'
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(image).save(path)
        for architecture in ('resnet50','efficientnet_b0'):
            command=[sys.executable,str(PROJECT/'train.py'),'--model',architecture,'--epochs','1',
                     '--batch-size','2','--image-size','32','--data-root',str(root),
                     '--config-file',str(config_path),'--run-dir',str(root/f'run_{architecture}'),
                     '--no-augmentation','--device','cpu']
            environment={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
            completed=subprocess.run(command,cwd=PROJECT,capture_output=True,text=True,timeout=300,env=environment)
            if completed.returncode:
                raise RuntimeError(f'{architecture} failed:\n{completed.stdout}\n{completed.stderr}')
            model,metadata=load_model(architecture,config['models'][architecture],config,'cpu')
            image=next((root/'data'/'test').rglob('*.png'))
            outcome=predict(model,read_image(image),config,'cpu')
            assert metadata['classes']==config['classes']
            assert outcome['class'] in config['classes']
            maps=heatmaps(model,architecture,read_image(image),config,'cpu',config['classes'].index(outcome['class']))
            assert set(maps)=={'Grad-CAM','Grad-CAM++','Eigen-CAM'}
            print(f'{architecture}: trained, reloaded, predicted {outcome["class"]}, generated 3 heatmaps',flush=True)


if __name__=='__main__': main()
