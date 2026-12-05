#!/usr/bin/env python3
"""Fetch pinned verifier code and provision the NLTK resources it expects."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.verifiers import Verifier

NEMOTRON = "training/third_party/verifiable-instructions/verifiable_instructions"
IFEVAL = "evals/verifier/score_functions/instruction_following/google_ifeval"
AIME = "evals/verifier/score_functions/math/aime.py"
VENDOR = {
    "open-mopd": ("https://github.com/BytedTsinghua-SIA/Open-MOPD.git",
                  "4809a96cf85a869106ff0ff3f37d0a51e12010ae",
                  ["/README.md", f"/{NEMOTRON}/", f"/{IFEVAL}/", f"/{AIME}"],
                  [f"{NEMOTRON}/instructions_registry.py", f"{IFEVAL}/instructions_registry.py", AIME]),
    "ifbench": ("https://github.com/allenai/IFBench.git",
                "488918665d53f867fa908a293769ec6e71e74aec",
                ["/LICENSE", "/ifbench/*.py", "!/ifbench/data/"],
                ["ifbench/instructions_registry.py"]),
}
NLTK_RESOURCES = {
    "punkt": "tokenizers",
    "punkt_tab": "tokenizers",
    "stopwords": "corpora",
    "averaged_perceptron_tagger_eng": "taggers",
}


def git(directory: Path, *argv: str, source: str | None = None) -> str:
    if source is not None:
        process = subprocess.run(["git", "-C", str(directory), *argv], input=source, text=True, check=True)
        return process.stdout or ""
    return subprocess.check_output(["git", "-C", str(directory), *argv], text=True).strip()


def verify_checkout(directory: Path, revision: str, required: list[str]) -> None:
    if git(directory, "rev-parse", "HEAD") != revision:
        raise RuntimeError(f"Wrong verifier revision in {directory}. Move that checkout aside and rerun.")
    if git(directory, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"Modified tracked verifier files in {directory}. Restore them or move the checkout aside.")
    if any(not (directory / item).is_file() for item in required):
        raise RuntimeError(f"Required verifier files missing in {directory}.")


def checkout(directory: Path, source: str, revision: str, sparse: list[str], required: list[str], check_only: bool) -> None:
    if not directory.exists() and not check_only:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as staging:
            temp = Path(staging) / "checkout"
            temp.mkdir()
            git(temp, "init", "-q")
            git(temp, "remote", "add", "origin", source)
            git(temp, "config", "remote.origin.promisor", "true")
            git(temp, "config", "remote.origin.partialclonefilter", "blob:none")
            git(temp, "fetch", "--no-tags", "--depth=1", "--filter=blob:none", "origin", revision)
            git(temp, "sparse-checkout", "set", "--no-cone", "--stdin", source="\n".join(sparse) + "\n")
            git(temp, "checkout", "--detach", revision)
            verify_checkout(temp, revision, required)
            temp.rename(directory)
    verify_checkout(directory, revision, required)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def provision_nltk(directory: Path, check_only: bool) -> dict:
    os.environ["NLTK_DATA"] = str(directory)
    import nltk

    nltk.data.path[:] = [str(directory)]
    if not check_only:
        directory.mkdir(parents=True, exist_ok=True)
        nltk.download(list(NLTK_RESOURCES), download_dir=directory, quiet=True, raise_on_error=True)
    resources = {}
    for name, category in NLTK_RESOURCES.items():
        nltk.data.find(f"{category}/{name}/")
        archive = directory / category / f"{name}.zip"
        resources[name] = {"archive_sha256": sha256(archive) if archive.is_file() else None}
    sentences = nltk.sent_tokenize("The red fox runs. The blue bird flies.")
    words = nltk.word_tokenize("The red fox runs.")
    if len(sentences) != 2 or not nltk.pos_tag(words) or "the" not in nltk.corpus.stopwords.words("english"):
        raise RuntimeError("NLTK runtime checks did not produce expected results")
    # IFBench has a lazy downloader. Fail the preflight if its imports try using it.
    def forbid_download(*args, **kwargs):
        raise RuntimeError("Unexpected NLTK download during offline checker preflight")
    nltk.download = forbid_download
    return resources


def smoke_check(upstream: Path) -> dict[str, list[str]]:
    verifier = Verifier(upstream)
    fixtures = {
        "math_verify": ({"domain": "math", "answer": "1/2"}, r"\boxed{0.5}", r"\boxed{2}"),
        "open_mopd_aime": ({"domain": "math", "answer": "025"}, r"\boxed{25}", r"\boxed{26}"),
    }
    for name in ("nemotron_if", "ifeval", "ifbench"):
        meta = {"instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]}
        record = {"domain": "if", "prompt": "Produce valid JSON.", "metadata": meta}
        prefix = "<think>\n</think>\n" if name == "nemotron_if" else ""
        fixtures[name] = (record, prefix + '{"ok": true}', prefix + "Ordinary prose.")
    outcomes = {}
    for evaluator, (record, valid, invalid) in fixtures.items():
        record = dict(record, evaluator=evaluator)
        results = [verifier.verify(record, text) for text in (valid, invalid)]
        outcomes[evaluator] = [result.status for result in results]
        if outcomes[evaluator] != ["pass", "fail"]:
            raise RuntimeError(f"Checker preflight failed for {evaluator}: {[r.to_dict() for r in results]}")
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor-root", type=Path, default=ROOT / "vendor")
    parser.add_argument("--nltk-data", type=Path, default=ROOT / ".cache/nltk_data")
    parser.add_argument("--check-only", action="store_true", help="Run revision checks and synthetic fixtures without downloads")
    args = parser.parse_args()
    vendor = args.vendor_root.expanduser().resolve()
    nltk_data = args.nltk_data.expanduser().resolve()
    sources = {}
    for name, (url, revision, sparse, required) in VENDOR.items():
        checkout(vendor / name, url, revision, sparse, required, args.check_only)
        sources[name] = {"url": url, "revision": revision}
    # Use the verified sibling in this process even if an inherited variable names another checkout.
    os.environ["OPENOPD_IFBENCH_REPO"] = str(vendor / "ifbench")
    resources = provision_nltk(nltk_data, args.check_only)
    outcomes = smoke_check(vendor / "open-mopd")
    packages = {name: importlib.metadata.version(name) for name in
                ("math-verify", "latex2sympy2-extended", "sympy", "nltk", "langdetect",
                 "immutabledict", "pandas", "absl-py", "emoji", "syllapy")}
    print(json.dumps({"vendor": sources, "nltk_data": str(nltk_data), "resources": resources,
                      "packages": packages, "synthetic_results": outcomes}, indent=2))


if __name__ == "__main__":
    main()
