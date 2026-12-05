#!/usr/bin/env python3
"""Preserve a full HF checkpoint losslessly against its pinned base model."""

import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import sys
import tempfile

import numpy as np


MAGIC = b"MOPD-checkpoint-delta-v1\n"
BLOCK = 8 * 1024 * 1024
MAX_HEADER = 100_000_000


def read_bytes(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"Unexpected end of file while reading {size} bytes")
    return data


def read_header(stream):
    prefix = read_bytes(stream, 8)
    size = struct.unpack("<Q", prefix)[0]
    if size > MAX_HEADER:
        raise ValueError(f"Header exceeds {MAX_HEADER} bytes")
    data = read_bytes(stream, size)
    return prefix + data, json.loads(data)


def write_header(stream, values):
    data = json.dumps(values, separators=(",", ":"), allow_nan=False).encode()
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)


def tensor_ranges(header):
    tensors = [(value["data_offsets"][0], value["data_offsets"][1], name, value)
               for name, value in header.items() if name != "__metadata__"]
    return sorted(tensors)


def base_tensors(base, stack):
    index = {}
    for path in sorted(base.glob("*.safetensors")):
        stream = stack.enter_context(path.open("rb"))
        raw, tensors = read_header(stream)
        for start, end, name, spec in tensor_ranges(tensors):
            if name in index:
                raise ValueError(f"Duplicate base tensor {name}")
            index[name] = stream, len(raw) + start, end - start, spec
    if not index:
        raise FileNotFoundError(f"No base safetensors found in {base}")
    return index


def can_use_base(name, spec, size, index):
    entry = index.get(name)
    return (entry is not None and spec["dtype"] == "BF16"
            and entry[2] == size and entry[3]["dtype"] == spec["dtype"]
            and entry[3]["shape"] == spec["shape"] and size % 2 == 0)


def encode_delta(current, base):
    # BF16 words usually move only a few representable values. A signed,
    # modular distance followed by zigzag encoding preserves all bit patterns,
    # including sign crossings, while keeping the typical change small.
    target = np.frombuffer(current, dtype="<u2")
    source = np.frombuffer(base, dtype="<u2")
    distance = np.subtract(target, source, dtype=np.uint16)
    encoded = (distance << 1) ^ (np.uint16(0) - (distance >> 15))
    return encoded.astype("<u2", copy=False).view(np.uint8).reshape(-1, 2).T.tobytes()


def decode_delta(encoded, base):
    interleaved = np.frombuffer(encoded, dtype=np.uint8).reshape(2, -1).T.copy()
    zigzag = interleaved.view("<u2").reshape(-1)
    source = np.frombuffer(base, dtype="<u2")
    distance = (zigzag >> 1) ^ (np.uint16(0) - (zigzag & 1))
    return np.add(source, distance, dtype=np.uint16).astype("<u2", copy=False).tobytes()


def transfer(stream, sink, size, digest, base=None, packing=False):
    if size < 0:
        raise ValueError("Invalid negative stream extent")
    if base is not None:
        base_stream, base_offset = base[:2]
        base_stream.seek(base_offset)
    remaining = size
    while remaining:
        count = min(BLOCK, remaining)
        payload = read_bytes(stream, count)
        if base is None:
            original = encoded = payload
        else:
            reference = read_bytes(base_stream, count)
            if packing:
                original = payload
                encoded = encode_delta(payload, reference)
            else:
                original = decode_delta(payload, reference)
                encoded = payload
        digest.update(original)
        if sink is not None:
            sink.write(encoded if packing else original)
        remaining -= count


def tensor_file(stream, sink, size, names, index, digest, packing):
    raw, header = read_header(stream)
    digest.update(raw)
    if sink is not None:
        sink.write(raw)
    cursor = 0
    for start, end, name, spec in tensor_ranges(header):
        # Empty tensors may have an offset shared with a nonempty tensor.
        if start == end:
            continue
        transfer(stream, sink, start - cursor, digest, packing=packing)
        reference = None
        if name in names:
            if not can_use_base(name, spec, end - start, index):
                raise ValueError(f"Missing or incompatible base tensor {name}")
            reference = index[name]
        transfer(stream, sink, end - start, digest, reference, packing)
        cursor = end
    transfer(stream, sink, size - len(raw) - cursor, digest, packing=packing)


def checkpoint_files(checkpoint, index):
    entries = []
    for file in sorted(checkpoint.rglob("*")):
        if file.is_symlink():
            raise ValueError(f"Checkpoint contains symlink {file}")
        if not file.is_file():
            continue
        relative = file.relative_to(checkpoint).as_posix()
        item = {"name": relative, "size": file.stat().st_size}
        if file.suffix == ".safetensors":
            with file.open("rb") as stream:
                _, header = read_header(stream)
            item["base_tensors"] = [name for start, end, name, spec in tensor_ranges(header)
                                    if can_use_base(name, spec, end - start, index)]
        entries.append(item)
    if not any("base_tensors" in entry for entry in entries):
        raise FileNotFoundError(f"No checkpoint safetensors found in {checkpoint}")
    return entries


def pack(base, checkpoint, destination, level):
    with ExitStack() as stack:
        base_index = base_tensors(base, stack)
        files = checkpoint_files(checkpoint, base_index)
        archive = stack.enter_context(gzip.GzipFile(fileobj=destination, mode="wb", compresslevel=level, mtime=0))
        archive.write(MAGIC)
        write_header(archive, {"files": files})
        for item in files:
            name, size = item["name"], item["size"]
            digest = hashlib.sha256()
            with (checkpoint / name).open("rb") as stream:
                if "base_tensors" in item:
                    tensor_file(stream, archive, size, set(item["base_tensors"]), base_index, digest, True)
                else:
                    transfer(stream, archive, size, digest, packing=True)
                if stream.read(1):
                    raise ValueError(f"Checkpoint file changed while packing {name}")
            archive.write(digest.digest())
            print(f"packed {name} ({size} bytes, sha256 {digest.hexdigest()})", file=sys.stderr)


def safe_name(raw):
    name = PurePosixPath(raw)
    if name.is_absolute() or ".." in name.parts or not name.parts or name.as_posix() != raw:
        raise ValueError(f"Invalid archive path {raw!r}")
    return name


def restore(base, source, output):
    with ExitStack() as stack:
        base_index = base_tensors(base, stack)
        archive = stack.enter_context(gzip.GzipFile(fileobj=source, mode="rb"))
        if read_bytes(archive, len(MAGIC)) != MAGIC:
            raise ValueError("Unrecognized archive format")
        _, metadata = read_header(archive)
        seen = set()
        for item in metadata["files"]:
            name, size = safe_name(item["name"]), item["size"]
            if name in seen:
                raise ValueError(f"Duplicate file in archive: {name}")
            seen.add(name)
            with ExitStack() as file_stack:
                destination = None
                if output is not None:
                    path = output / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    destination = file_stack.enter_context(path.open("xb"))
                digest = hashlib.sha256()
                if "base_tensors" in item:
                    tensor_file(archive, destination, size, set(item["base_tensors"]), base_index, digest, False)
                else:
                    transfer(archive, destination, size, digest)
                if read_bytes(archive, 32) != digest.digest():
                    raise ValueError(f"Checksum mismatch for {name}; confirm the base revision and archive integrity")
                print(f"verified {name} ({size} bytes, sha256 {digest.hexdigest()})", file=sys.stderr)
        if archive.read(1):
            raise ValueError("Unexpected trailing data")
    print(f"Round-trip verified {len(seen)} checkpoint files", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for action in ("pack", "verify", "restore"):
        command = subcommands.add_parser(action)
        command.add_argument("--base", type=Path, required=True)
        if action == "pack":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--output", required=True, help="New archive path or '-' for stdout")
            command.add_argument("--gzip-level", type=int, choices=range(1, 10), default=3)
        else:
            command.add_argument("--archive", required=True, help="Archive path or '-' for stdin")
            if action == "restore":
                command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        if args.output == "-":
            pack(args.base, args.checkpoint, sys.stdout.buffer, args.gzip_level)
        else:
            path = Path(args.output)
            if path.exists():
                raise FileExistsError(path)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    pack(args.base, args.checkpoint, stream, args.gzip_level)
                    stream.flush()
                    path.hardlink_to(temporary)
                finally:
                    temporary.unlink(missing_ok=True)
    else:
        with ExitStack() as stack:
            source = sys.stdin.buffer if args.archive == "-" else stack.enter_context(Path(args.archive).open("rb"))
            if args.action == "verify":
                restore(args.base, source, None)
            else:
                output = args.output
                if output.exists():
                    raise FileExistsError(output)
                temporary = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}."))
                try:
                    restore(args.base, source, temporary)
                    temporary.rename(output)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
