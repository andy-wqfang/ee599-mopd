#!/usr/bin/env python3
"""Build a source-only archive for private-repository Colab bootstrapping.

Only Git-tracked regular files are included. Untracked artifacts, credentials,
checkpoints, symlinks and the .git directory are never copied. Run after staging
the intended source files; the archive records the exact bytes by SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=root
    ).decode().split("\0")
    files = sorted(path for path in files if path)
    if not files:
        raise SystemExit("No tracked files. Stage the intended source files first.")
    manifest = {"schema_version": 1, "files": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for relative in files:
                path = root / relative
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Not a regular source file: {relative}")
                data = path.read_bytes()
                manifest["files"][relative] = {
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()
                }
                info = tarfile.TarInfo(f"ee599-mopd/{relative}")
                info.size = len(data)
                info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                archive.addfile(info, io.BytesIO(data))
            data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
            info = tarfile.TarInfo("ee599-mopd/SOURCE_MANIFEST.json")
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
        temporary.replace(args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(json.dumps({"archive": str(args.output.resolve()), "files": len(files),
                      "bytes": args.output.stat().st_size,
                      "sha256": hashlib.file_digest(args.output.open("rb"), "sha256").hexdigest()}))


if __name__ == "__main__":
    main()
