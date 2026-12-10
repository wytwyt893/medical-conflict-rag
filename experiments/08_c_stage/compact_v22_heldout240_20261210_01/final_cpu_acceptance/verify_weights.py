"""Stream frozen weight files as bytes; no model runtime."""
from pathlib import Path
import hashlib, json
out = Path(__file__).resolve().parent
cfg = json.loads((out.parent/'configs/run_config.json').read_text())
rows = {}
for model, spec in cfg['models'].items():
    rows[model] = {}
    for filename, expected in spec['files_sha256'].items():
        with (Path(spec['path']) / filename).open('rb') as f:
            h = hashlib.sha256()
            for part in iter(lambda: f.read(8 << 20), b''):
                h.update(part)
        if h.hexdigest() != expected:
            raise ValueError(f'{model} {filename}: weight identity mismatch')
        rows[model][filename] = h.hexdigest()
(out/'weight_hashes.json').write_text(json.dumps(rows, indent=2)+'\n')
