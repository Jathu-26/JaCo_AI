"""Remove later cross-split duplicates from the prepared local split only."""
from pathlib import Path
import yaml
from modules.dataset import leakage_report

root = Path(__file__).resolve().parent
config = yaml.safe_load((root / 'config.yaml').read_text(encoding='utf-8'))
conflicts = leakage_report(root / 'data', config['classes'])
paths = {Path(item['second']).resolve() for item in conflicts}
data = (root / 'data').resolve()
for path in paths:
    if not path.is_relative_to(data) or not path.is_file():
        raise RuntimeError(f'Unsafe split path: {path}')
for path in sorted(paths):
    path.unlink()
    print(f'Removed generated split link: {path.relative_to(root)}')
print(f'Removed {len(paths)} duplicate links; source dataset is untouched')
