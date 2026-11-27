from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd


def record(model: str, checkpoint: str, dataset: str, split: str, image_id: str, experiment: str, parameters: dict, seed: int, metric: str, value: float) -> dict:
    return {'model': model, 'checkpoint': checkpoint, 'dataset': dataset, 'split': split, 'image_id': image_id,
            'experiment': experiment, 'parameters': json.dumps(parameters, sort_keys=True), 'seed': seed,
            'metric': metric, 'value': float(value), 'timestamp_utc': datetime.now(timezone.utc).isoformat()}


def save_records(rows: list[dict], path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
