"""Approximate the scores of 8,192-token prefixes using decoded text.

Run from the workspace root with mopd-experiments/.venv/bin/python -B.
The thinking-enabled generation template adds no checker prefix. Saved text
excludes terminal EOS. A re-encoding may segment it differently, so also
check cutoffs shifted by the observed length discrepancy in either direction.
These are sensitivity checks, not a regeneration at the shorter budget.
"""
import csv
import gzip
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

sys.path.insert(0, "mopd-mechanistic")
from src.verifiers import Verifier

BUDGET = 8192
DEST = Path(__file__).parent / "budget_check.csv"
verifier = Verifier("mopd-experiments/vendor/open-mopd")
with open("mopd-mechanistic/data/dev.jsonl") as handle:
    dev = {r["id"]: r for r in map(json.loads, handle)}


def score(question, text):
    result = verifier.verify(question, text)
    if result.status not in {"pass", "fail"}:
        raise ValueError(f"Could not verify {question['id']}: {result.reason}")
    return result.status


def rescore(model_id, model):
    tokenizer = Tokenizer.from_file(f"mopd-pilot/models/{model}/tokenizer.json")
    path = Path("mopd-tml-study/results/evals") / model_id / "responses.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        for r in map(json.loads, stream):
            if r["domain"] != "math":
                continue
            question = dev[r["id"]]
            text = r["checker_response"]
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            delta = len(ids) - (r["generated_tokens"] - int(r["hit_eos"]))
            assert tokenizer.decode(ids, skip_special_tokens=False) == text
            clipped = r["generated_tokens"] > BUDGET
            assert (len(ids) > BUDGET) == clipped

            def prefix(offset):
                return tokenizer.decode(ids[:BUDGET + offset], skip_special_tokens=False)

            partial = prefix(0) if clipped else text
            central = score(question, partial)
            lower = upper = central
            if clipped and delta:
                lower = score(question, prefix(-abs(delta)))
                upper = score(question, prefix(abs(delta)))
            yield dict(model_id=model_id, prompt_id=r["id"], tokens=r["generated_tokens"],
                       eos=r["hit_eos"], length_diff=delta, clipped=clipped,
                       archived_30k=r["verification"]["status"], prefix_score=central,
                       shorter_cut=lower, longer_cut=upper, has_box="\\boxed" in partial,
                       has_close_tag="</think>" in partial)


if __name__ == "__main__":
    output = []
    for mid, model_name in [("MixSFT", "student"), ("RL-Math", "math_teacher")]:
        rows = list(rescore(mid, model_name))
        assert len(rows) == 128
        print(mid, "8k passes", sum(r["prefix_score"] == "pass" for r in rows),
              "of which truncated", sum(r["prefix_score"] == "pass" and r["clipped"] for r in rows),
              "length mismatches", sum(r["length_diff"] != 0 for r in rows),
              "sensitive grades", sum(not (r["shorter_cut"] == r["prefix_score"] == r["longer_cut"])
                                      for r in rows))
        output.extend(rows)
    with DEST.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
