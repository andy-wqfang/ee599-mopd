#!/usr/bin/env python3
"""Install the pinned CUDA 13 vLLM wheel into a new venv. Does not use the GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse
import json
import time

VERSION = "0.34.0"
TORCH = "2.14.0"


def isolated_pip(venv, env):
    original_pip = [sys.executable, "-I", "-m", "pip"]
    original_pip_version = subprocess.check_output([*original_pip, "--version"], env=env, text=True).strip()
    help_text = subprocess.check_output([*original_pip, "--help"], env=env, text=True)
    if "--python <python>" not in help_text:
        raise RuntimeError("The original interpreter needs pip with the --python option (pip 22.3 or newer)")
    # Colab's distro Python may disable ensurepip. External pip targets the
    # new interpreter without installing/upgrading anything in the original.
    subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(venv)], env=env, check=True)
    target = str(venv / "bin" / "python")
    return [*original_pip, "--python", target], target, original_pip_version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, required=True, help="New, nonexistent local venv path")
    args = parser.parse_args()
    venv = args.venv.absolute()
    if venv.exists():
        parser.error("Choose a new venv path. Existing installs remain untouched.")
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        parser.error("vLLM 0.34.0 wheels need Python 3.11–3.14")
    env = {key: os.environ[key] for key in ("HOME", "LANG", "LC_ALL", "TMPDIR", "PATH") if key in os.environ}
    env.update(PIP_CONFIG_FILE=os.devnull, CUDA_VISIBLE_DEVICES="", VLLM_NO_USAGE_STATS="1",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    started = time.monotonic()
    pip, exe, original_pip_version = isolated_pip(venv, env)
    report = venv / "wheel-install-report.json"
    subprocess.run([*pip, "install", "--disable-pip-version-check", "--no-cache-dir", "--only-binary=:all:",
                    "--index-url", "https://pypi.org/simple",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu130",
                    "--report", str(report), f"vllm=={VERSION}", f"torch=={TORCH}", "nvidia-ml-py"],
                   env=env, check=True)
    lock = {}
    for item in json.loads(report.read_text())["install"]:
        info = item["download_info"]
        wheel = urlparse(info["url"])
        digest = info.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not wheel.path.endswith(".whl") or not digest or len(digest) != 64:
            raise RuntimeError("Wheel report is missing a wheel URL or SHA-256")
        lock[item["metadata"]["name"]] = {"version": item["metadata"]["version"], "sha256": digest, "url": info["url"]}
    subprocess.run([*pip, "check"], env=env, check=True)
    with (venv / "pip-freeze.txt").open("w") as lockfile:
        subprocess.run([*pip, "freeze", "--all"], env=env, stdout=lockfile, check=True)
    check = """
import json, platform, sys
import torch, vllm, pynvml
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest
print(json.dumps(dict(python=sys.version, executable=sys.executable, libc=platform.libc_ver(),
                      vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda)))
"""
    lines = subprocess.check_output([exe, "-I", "-c", check], env=env, text=True).splitlines()
    versions = json.loads(lines[-1])
    if versions["vllm"] != VERSION or versions["torch"].split("+")[0] != TORCH or versions["cuda"] != "13.0":
        raise RuntimeError(f"Wrong installed vLLM / Torch / CUDA ABI: {versions}")
    receipt = dict(versions=versions, wheels=lock, installation_seconds=time.monotonic() - started,
                   installer_python=sys.executable, installer_pip_version=original_pip_version,
                   installer_mode="external-pip--python; venv --without-pip")
    (venv / "install-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"CPU import check passed. Use {exe}; wheel provenance is in {venv / 'install-receipt.json'}.")


if __name__ == "__main__":
    main()
