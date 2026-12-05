from pathlib import Path, PurePosixPath
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

root = Path('/content/mopd-mechanistic')
archive = Path('/content/mopd-mechanistic-source.tar.gz')
sidecar = Path(str(archive) + '.sha256')
match = re.fullmatch(r'([0-9a-f]{64})(?:[ \t]+\*?' + re.escape(archive.name) + r')?\s*',
                     sidecar.read_text(encoding='utf-8'))
if not match:
    raise ValueError(f'Invalid archive SHA-256 sidecar: {sidecar}')
with archive.open('rb') as stream:
    archive_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
if archive_sha != match.group(1):
    raise ValueError(f'Uploaded source archive checksum mismatch: {archive_sha}')
manifest_name = 'SOURCE_MANIFEST.json'
with tempfile.TemporaryDirectory(prefix='.mopd-source-', dir=root.parent) as tmp:
    scratch = Path(tmp)
    with tarfile.open(archive) as source:
        prefix = root.name + '/'
        entries = {}
        for member in source.getmembers():
            if not member.name.startswith(prefix) or not member.isfile():
                raise ValueError(f'Unexpected source archive entry {member.name!r}')
            key = member.name[len(prefix):]
            relative = PurePosixPath(key)
            if (not relative.parts or relative.is_absolute() or '..' in relative.parts
                    or relative.as_posix() != key or key in entries):
                raise ValueError(f'Unsafe or duplicate source entry {member.name!r}')
            entries[key] = member
        manifest = json.loads(source.extractfile(entries[manifest_name]).read())
        if manifest['schema_version'] != 1 or set(entries) != set(manifest['files']) | {manifest_name}:
            raise ValueError('Source archive membership does not match SOURCE_MANIFEST.json')
        for key, member in entries.items():
            path = scratch / key
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as stream, path.open('xb') as target:
                shutil.copyfileobj(stream, target)
            if key != manifest_name:
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if manifest['files'][key] != {'bytes': path.stat().st_size, 'sha256': digest}:
                    raise ValueError(f'Extracted source manifest mismatch: {key}')
            path.chmod(member.mode & 0o755)
    for key in sorted(entries):
        target = root / key
        if target.resolve() != target:
            raise ValueError(f'Existing source path traverses a symlink: {target}')
    for key in sorted(entries, key=lambda key: (key == manifest_name, key)):
        target = root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        (scratch / key).replace(target)
print(json.dumps({'source_verified_files': len(manifest['files']), 'source_archive_sha256': archive_sha}), flush=True)
os.chdir(root)
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
gpu = torch.cuda.get_device_properties(0)
inventory = {'gpu':gpu.name, 'vram_gib':gpu.total_memory/2**30,
             'torch':torch.__version__, 'cuda':torch.version.cuda, 'python':sys.version,
             'disk_free_gib':shutil.disk_usage('/content').free/2**30,
             'meminfo':Path('/proc/meminfo').read_text(), 'source_archive_sha256':archive_sha,
             'source_verified_files': len(manifest['files'])}
(root / 'runtime-inventory.json').write_text(json.dumps(inventory, indent=2))
print(json.dumps(inventory, indent=2), flush=True)
models = Path('/content/ee599/models')
models.mkdir(parents=True, exist_ok=True)
if not (root / 'models').exists():
    (root / 'models').symlink_to(models, target_is_directory=True)
os.environ['NLTK_DATA'] = str(root / '.cache/nltk_data')
os.environ['TEST_STUDENT_TOKENIZER'] = str(models / 'student')
os.environ['TEST_C100_RESPONSES'] = str(root / 'artifacts/full-C100-dev-responses.jsonl')
started = time.monotonic()
stop = threading.Event()
def heartbeat():
    while not stop.wait(30):
        print(json.dumps({'phase':'bootstrap', 'elapsed_seconds':round(time.monotonic()-started)}), flush=True)
worker = threading.Thread(target=heartbeat, daemon=True)
worker.start()
try:
    requirements_argv = [sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt']
    print('Bootstrap command:', requirements_argv, flush=True)
    subprocess.run(requirements_argv, cwd=root, check=True)
    from packaging.version import Version

    def installed_version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    torchao_before = installed_version('torchao')
    if torchao_before is not None and Version(torchao_before) < Version('0.16.0'):
        print('Removing incompatible optional TorchAO for plain BF16 LoRA:', torchao_before, flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchao'], cwd=root, check=True)
        if installed_version('torchao') is not None:
            raise RuntimeError('Incompatible optional TorchAO is still installed')
    inventory['optional_torchao'] = {'before': torchao_before, 'after': installed_version('torchao')}
    for argv in ([sys.executable,'-u','scripts/prepare_vendor.py'],
                 [sys.executable,'-u','scripts/prepare_models.py','--models-root',str(models)],
                 [sys.executable,'-m','unittest','discover','-s','tests','-v']):
        print('Bootstrap command:',argv,flush=True)
        subprocess.run(argv,cwd=root,check=True)
    inventory['bootstrap_tests'] = {
        'completed': True,
        'archived_replay_fixture_present': Path(os.environ['TEST_C100_RESPONSES']).is_file(),
    }
    if not inventory['bootstrap_tests']['archived_replay_fixture_present']:
        print('Archived replay test skipped until Stage 1 artifacts are verified', flush=True)
    inventory['bootstrap_seconds']=time.monotonic()-started
    inventory['dependencies']={name:importlib.metadata.version(name) for name in ('transformers','peft','huggingface-hub','accelerate')}
    (root/'bootstrap-complete.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print('BOOTSTRAP_COMPLETE',flush=True)
finally:
    stop.set()
