from __future__ import annotations
import argparse
import json
import random
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from modules.dataset import samples, leakage_report
from modules.model_loader import architecture
from modules.preprocessing import read_image

ROOT=Path(__file__).resolve().parent

class ImageSet(Dataset):
    def __init__(self, items, config, train=False):
        self.items=items; p=config['preprocessing']
        self.transform=transforms.Compose([transforms.ToPILImage(),transforms.Resize((p['size'],p['size'])),
            transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda x:x),
            transforms.ToTensor(),transforms.Normalize(p['mean'],p['std'])])
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        path,label=self.items[i]; return self.transform(read_image(path)),label

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--model',choices=['resnet50','efficientnet_b0','jaco_cnn','both'],required=True)
    parser.add_argument('--data-root',type=Path,default=ROOT)
    parser.add_argument('--config-file',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--pretrained',action='store_true')
    parser.add_argument('--weight-decay',type=float,default=1e-4)
    parser.add_argument('--scheduler',choices=['none','cosine','step'],default='none')
    parser.add_argument('--seed',type=int,default=42); parser.add_argument('--epochs',type=int,default=10); parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--learning-rate',type=float,default=1e-4)
    parser.add_argument('--optimizer',choices=['AdamW','SGD'],default='AdamW')
    parser.add_argument('--image-size',type=int,default=224)
    parser.add_argument('--early-stopping',type=int,default=0)
    parser.add_argument('--no-augmentation',action='store_true')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--events-file',type=Path)
    parser.add_argument('--cancel-file',type=Path)
    args=parser.parse_args()
    if args.model=='both':
        for model_name in ('resnet50','efficientnet_b0'):
            command=[sys.executable,str(Path(__file__)),*sys.argv[1:]]
            command[command.index('--model')+1]=model_name
            result=subprocess.run(command)
            if result.returncode: raise SystemExit(result.returncode)
        if args.events_file:
            with args.events_file.open('a',encoding='utf-8') as stream: stream.write(json.dumps({'event':'completed','models':['resnet50','efficientnet_b0']})+'\n')
        return
    config=yaml.safe_load(args.config_file.read_text(encoding='utf-8')) if args.config_file.suffix in ('.yaml','.yml') else json.loads(args.config_file.read_text(encoding='utf-8'))
    config['preprocessing']['size']=args.image_size
    data_root=args.data_root.resolve()
    run_dir=args.run_dir or data_root/'results'/'training'/'manual'
    run_dir.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    conflicts=leakage_report(data_root/'data',config['classes'])
    if conflicts: raise RuntimeError(f'{len(conflicts)} possible cross-split duplicates detected; resolve before training')
    train_items=samples(data_root/'data','train',config['classes']); val_items=samples(data_root/'data','validation',config['classes'])
    if not train_items or not val_items: raise RuntimeError('Both train and validation labelled folders are required')
    for split_name,items in (('train',train_items),('validation',val_items)):
        missing=[name for index,name in enumerate(config['classes']) if not any(label==index for _,label in items)]
        if missing: raise RuntimeError(f'{split_name} split has no samples for: {missing}')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    last_path=run_dir/f'last_{args.model}.pth'
    state=torch.load(last_path,map_location='cpu',weights_only=True) if args.resume and last_path.exists() else None
    model=architecture(args.model,len(config['classes']),args.pretrained and state is None).to(device)
    if state: model.load_state_dict(state['model'])
    train=DataLoader(ImageSet(train_items,config,not args.no_augmentation),batch_size=args.batch_size,shuffle=True,num_workers=0)
    validation=DataLoader(ImageSet(val_items,config),batch_size=args.batch_size,num_workers=0)
    optimizer=(torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay) if args.optimizer=='AdamW' else torch.optim.SGD(model.parameters(),lr=args.learning_rate,momentum=.9,weight_decay=args.weight_decay))
    scheduler=(torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs) if args.scheduler=='cosine' else torch.optim.lr_scheduler.StepLR(optimizer,max(1,args.epochs//3)) if args.scheduler=='step' else None)
    if state:
        optimizer.load_state_dict(state['optimizer'])
        if scheduler and state.get('scheduler'): scheduler.load_state_dict(state['scheduler'])
        if state.get('python_rng'): random.setstate(state['python_rng'])
        if state.get('numpy_rng'):
            kind, values, position, gaussian, cached = state['numpy_rng']
            np.random.set_state((kind, np.asarray(values,dtype=np.uint32), position, gaussian, cached))
        if state.get('torch_rng') is not None: torch.set_rng_state(state['torch_rng'])
        if device == 'cuda' and state.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
    best=float(state['best']) if state else float('inf'); no_improvement=int(state['no_improvement']) if state else 0
    history=state['history'] if state else []
    first_epoch=int(state['epoch'])+1 if state else 0
    started=time.perf_counter()
    def event(payload):
        if args.events_file:
            args.events_file.parent.mkdir(parents=True,exist_ok=True)
            with args.events_file.open('a',encoding='utf-8') as output: output.write(json.dumps(payload)+'\n')
    event({'event':'started','device':device,'epochs':args.epochs,'model':args.model,'resumed_from_epoch':first_epoch})
    for epoch in range(first_epoch,args.epochs):
        if args.cancel_file and args.cancel_file.exists(): event({'event':'cancelled','epoch':epoch}); return
        model.train(); train_total=0.; train_count=0; train_correct=0
        for batch_number,(x,y) in enumerate(train,1):
            if args.cancel_file and args.cancel_file.exists(): event({'event':'cancelled','epoch':epoch}); return
            optimizer.zero_grad(); prediction=model(x.to(device)); loss=torch.nn.functional.cross_entropy(prediction,y.to(device)); loss.backward(); optimizer.step()
            train_total+=loss.item()*len(y); train_count+=len(y); train_correct+=int((prediction.argmax(1).cpu()==y).sum())
            elapsed=time.perf_counter()-started
            event({'event':'batch','model':args.model,'epoch':epoch+1,'batch':batch_number,'batches':len(train),
                   'train_loss':train_total/train_count,'train_accuracy':train_correct/train_count,
                   'elapsed_seconds':elapsed,'eta_seconds':elapsed/max((epoch-first_epoch)*len(train)+batch_number,1)*max((args.epochs-epoch)*len(train)-batch_number,0)})
        model.eval(); total=0.; count=0; val_correct=0; val_predictions=[]; val_labels=[]
        with torch.inference_mode():
            for x,y in validation:
                prediction=model(x.to(device)); loss=torch.nn.functional.cross_entropy(prediction,y.to(device),reduction='sum'); total+=loss.item(); count+=len(y)
                labels=prediction.argmax(1).cpu(); val_correct+=int((labels==y).sum()); val_predictions.extend(labels.tolist()); val_labels.extend(y.tolist())
        val_loss=total/count; print(f'Epoch {epoch+1}: validation NLL {val_loss:.4f}')
        from sklearn.metrics import f1_score
        epoch_event={'event':'epoch','model':args.model,'epoch':epoch+1,'train_loss':train_total/train_count,'train_accuracy':train_correct/train_count,
               'validation_loss':val_loss,'validation_accuracy':val_correct/count,
               'validation_macro_f1':float(f1_score(val_labels,val_predictions,labels=list(range(len(config['classes']))),average='macro',zero_division=0)),
               'elapsed_seconds':time.perf_counter()-started}
        event(epoch_event); history.append(epoch_event)
        if val_loss<best:
            best=val_loss; no_improvement=0; path=Path(config['models'][args.model]); path=path if path.is_absolute() else ROOT/path; path.parent.mkdir(parents=True,exist_ok=True)
            metadata={'architecture':args.model,'classes':config['classes'],'preprocessing':config['preprocessing'],
                'seed':args.seed,'dataset_id':config['dataset_id'],'split_id':config['split_id'],
                'dataset_version':config.get('dataset_version'),'split_manifest':str(data_root/'split_manifest.csv'),
                'train_ids':[str(p.relative_to(data_root)) for p,_ in train_items],
                'validation_ids':[str(p.relative_to(data_root)) for p,_ in val_items],
                'best_epoch':epoch+1,'validation_accuracy':val_correct/count,
                'validation_macro_f1':float(f1_score(val_labels,val_predictions,labels=list(range(len(config['classes']))),average='macro',zero_division=0)),
                'validation_loss':val_loss,'training_history':history.copy(),
                'software_versions':{'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__)},
                'training':{'epochs':args.epochs,'batch_size':args.batch_size,'optimizer':args.optimizer,'learning_rate':args.learning_rate,
                            'weight_decay':args.weight_decay,'scheduler':args.scheduler,'pretrained':args.pretrained,
                            'augmentation':not args.no_augmentation,'early_stopping':args.early_stopping}}
            torch.save({'state_dict':model.cpu().state_dict(),'metadata':metadata},path); model.to(device)
        else: no_improvement+=1
        if scheduler: scheduler.step()
        numpy_rng=np.random.get_state()
        torch.save({'model':{key:value.cpu() for key,value in model.state_dict().items()},
                    'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict() if scheduler else None,
                    'epoch':epoch,'best':best,'no_improvement':no_improvement,'history':history,
                    'python_rng':random.getstate(),
                    'numpy_rng':(numpy_rng[0],numpy_rng[1].tolist(),numpy_rng[2],numpy_rng[3],numpy_rng[4]),
                    'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None},last_path)
        if args.early_stopping and no_improvement>=args.early_stopping:
            event({'event':'early_stopping','epoch':epoch+1}); break
    path=Path(config['models'][args.model]); path=path if path.is_absolute() else ROOT/path
    event({'event':'completed','checkpoint':str(path),'best_validation_loss':best,'model':args.model})
    print(f'Saved best validation checkpoint to {path}')

if __name__=='__main__': main()
