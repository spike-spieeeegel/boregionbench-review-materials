"""Restore large split manifests from byte-identical gzip copies; standard library only."""
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]

for record in json.loads((ROOT / 'MANIFEST_ARCHIVES.json').read_text(encoding='utf-8')):
    target = ROOT / record['path']
    raw = gzip.decompress(Path(str(target) + '.gz').read_bytes())
    assert len(raw) == record['bytes']
    assert hashlib.sha256(raw).hexdigest() == record['sha256']
    if target.exists():
        assert target.read_bytes() == raw, str(target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print('Verified split manifest:', record['path'])
