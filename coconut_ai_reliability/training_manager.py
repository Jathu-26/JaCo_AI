from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'results' / 'training'


def start_training(options: dict) -> dict:
    RUNS.mkdir(parents=True, exist_ok=True)
    active = [item for item in list_runs() if item['status'] in ('running','cancelling')]
    if active: raise RuntimeError('A training process is already running. Stop or finish it before starting another.')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    folder = RUNS / run_id; folder.mkdir()
    events = folder / 'events.jsonl'; cancel = folder / 'cancel.flag'; log = folder / 'console.log'
    config_file=folder/'config.json'; config_file.write_text(json.dumps(options['config'],indent=2),encoding='utf-8')
    command = [sys.executable, '-u', str(ROOT/'train.py'), '--model', options['model'], '--epochs', str(options['epochs']),
               '--batch-size', str(options['batch_size']), '--learning-rate', str(options['learning_rate']),
               '--optimizer', options['optimizer'], '--image-size', str(options['image_size']),
               '--early-stopping', str(options['early_stopping']), '--seed', str(options['seed']), '--device', options['device'],
               '--events-file', str(events), '--cancel-file', str(cancel), '--run-dir', str(folder),
               '--config-file',str(config_file),'--data-root',options['data_root'],
               '--weight-decay',str(options['weight_decay']),'--scheduler',options['scheduler']]
    if not options['augmentation']: command.append('--no-augmentation')
    if options.get('pretrained'): command.append('--pretrained')
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
    with log.open('w',encoding='utf-8') as stream:
        process = subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=flags)
    metadata={'run_id':run_id,'pid':process.pid,'started_utc':datetime.now(timezone.utc).isoformat(),'options':options,
              'command':command,'checkpoint':options['config']['models'].get(options['model'],'multiple checkpoints')}
    (folder/'run.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata


def _alive(pid: int) -> bool:
    try:
        if sys.platform == 'win32':
            import ctypes
            kernel=ctypes.windll.kernel32
            handle=kernel.OpenProcess(0x1000,False,pid)
            if not handle: return False
            code=ctypes.c_ulong()
            ok=kernel.GetExitCodeProcess(handle,ctypes.byref(code)); kernel.CloseHandle(handle)
            return bool(ok and code.value==259)
        os.kill(pid,0); return True
    except (OSError,PermissionError): return False


def read_run(run_id: str) -> dict:
    folder = RUNS / run_id
    metadata=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    events=[]
    if (folder/'events.jsonl').exists():
        for line in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines():
            try: events.append(json.loads(line))
            except json.JSONDecodeError: pass
    kind=events[-1]['event'] if events else None
    if _alive(metadata['pid']): status='cancelling' if (folder/'cancel.flag').exists() else 'running'
    elif kind=='completed': status='completed'
    elif kind=='cancelled': status='cancelled'
    elif kind=='early_stopping': status='completed'
    else: status='failed'
    return {**metadata,'status':status,'events':events,'log_path':str(folder/'console.log')}


def list_runs() -> list[dict]:
    if not RUNS.exists(): return []
    return [read_run(p.name) for p in sorted(RUNS.iterdir(),reverse=True) if (p/'run.json').is_file()]


def request_cancel(run_id: str) -> None:
    run=read_run(run_id)
    if run['status']!='running': raise RuntimeError('This training run is not running')
    (RUNS/run_id/'cancel.flag').touch()


def resume_training(run_id: str) -> dict:
    run=read_run(run_id)
    if run['status'] not in ('cancelled','failed'):
        raise RuntimeError('Only cancelled or interrupted runs can resume')
    folder=RUNS/run_id
    (folder/'cancel.flag').unlink(missing_ok=True)
    command=[*run['command'],'--resume']
    flags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0
    with (folder/'console.log').open('a',encoding='utf-8') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=flags)
    metadata={key:value for key,value in run.items() if key not in ('status','events','log_path')}
    metadata['pid']=process.pid
    metadata['resumed_utc']=datetime.now(timezone.utc).isoformat()
    (folder/'run.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata
