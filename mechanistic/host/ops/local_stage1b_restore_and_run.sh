#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/ee599
python3 - <<'PY'
import hashlib, shutil
from pathlib import Path
archive = Path('radeon-session-dec04/archives/study1b-C000-seed29-full.delta.gz')
expected = '9f52d3fef9b62ed9a814fa0ff7d2e26b239b26bf59f2a05eaa8100e4b06b636b'
with archive.open('rb') as handle:
    assert hashlib.file_digest(handle, 'sha256').hexdigest() == expected
target = Path('mopd-mechanistic/models/full-C000-local')
assert not target.exists(), 'Inspect existing reconstruction before retrying this launcher'
assert shutil.disk_usage('.').free >= 6167452178 + 4 * 2**30 + 64 * 2**20
target.parent.mkdir(parents=True, exist_ok=True)
print('Historical delta verified; reconstruction leaves the 4 GiB disk reserve.', flush=True)
PY
/home/ubuntu/ee599/mopd-experiments/.venv/bin/python /home/ubuntu/ee599/mopd-mechanistic/scripts/delta.py restore \
  --base /home/ubuntu/ee599/mopd-pilot/models/student \
  --archive /home/ubuntu/ee599/radeon-session-dec04/archives/study1b-C000-seed29-full.delta.gz \
  --output /home/ubuntu/ee599/mopd-mechanistic/models/full-C000-local
exec python3 -u /home/ubuntu/ee599/.tools/local_stage1b.py run
