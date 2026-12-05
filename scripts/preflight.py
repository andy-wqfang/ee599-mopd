"""Inventory a CPU or GPU Colab runtime and optionally enforce launch requirements."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

from monitor import GIB, memory, nvidia


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/ee599"))
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--min-vram-gib", type=float, default=0)
    parser.add_argument("--min-disk-gib", type=float, default=0)
    parser.add_argument("--min-available-ram-gib", type=float, default=0)
    args = parser.parse_args()
    root = args.root
    while not root.exists() and root != root.parent:
        root = root.parent
    packages = {}
    for name in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    rows = nvidia(["name", "memory.total", "memory.free", "driver_version"])
    vram = 0
    cuda = {"available": False}
    if packages["torch"]:
        try:
            import torch
            cuda = {"available": torch.cuda.is_available(), "wheel_cuda": torch.version.cuda,
                    "wheel_hip": torch.version.hip}
            if cuda["available"]:
                p = torch.cuda.get_device_properties(0)
                vram = p.total_memory / GIB
                cuda.update(name=p.name, vram_gib=round(vram, 1),
                            bf16_native=torch.cuda.is_bf16_supported(including_emulation=False))
        except (ImportError, OSError, RuntimeError) as error:
            cuda["error"] = str(error)
    ram = memory()
    disk = shutil.disk_usage(root).free / GIB
    failures = []
    if args.require_gpu and not (cuda.get("available") and cuda.get("bf16_native")):
        failures.append("A visible GPU with native BF16 is required. In Colab, select a supported GPU runtime.")
    if vram < args.min_vram_gib:
        failures.append(f"Visible GPU has {vram:.1f} GiB VRAM, below {args.min_vram_gib:g} GiB.")
    if disk < args.min_disk_gib:
        failures.append(f"Only {disk:.1f} GiB disk free, below {args.min_disk_gib:g} GiB.")
    if ram.get("MemAvailable", 0) < args.min_available_ram_gib:
        failures.append("Available host RAM is below the requested threshold.")
    print(json.dumps({"python": platform.python_version(), "packages": packages,
                      "cuda": cuda, "nvidia_name_total_mib_free_mib_driver": rows,
                      "host_ram_gib": ram, "local_disk_free_gib": round(disk, 1),
                      "failures": failures}, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
