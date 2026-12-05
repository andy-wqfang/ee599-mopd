from collections import Counter, defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import mean, median

root = Path.cwd()
out = Path("analysis/stage1a-full")
report = json.loads((out / "report.json").read_text())
assert report["mode"] == "full" and report["status"] == "complete" and report["expected_jobs"] == len(report["jobs"]) == 6
assert all(j["job_id"].startswith("stage1a-full-") for j in report["jobs"])
sources = [Path(p) for p in report["queue_paths"]] + [root / "data/screen.jsonl", root / "scripts/analyze_stage1.py"]

def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def token_counts(items, rank):
    result = Counter()
    for row in items:
        for token in row["top5"][:rank]:
            result[int(token["token_id"])] += 1
    return dict(result.most_common())

data = {}
toplines = []
runtime = []
prompt_hashes = defaultdict(set)
replays = {}
for job in report["jobs"]:
    name = job["model"]
    state = root / "host-logs/controller" / job["job_id"]
    sources += [state / "ledger.json", state / "receipt.json"]
    sources += [Path(info["path"]) for info in job["sources"].values()]
    records = rows(job["sources"]["position2.jsonl"]["path"])
    assert len(records) == 48 and Counter(row["domain"] for row in records) == {"math": 16, "if": 32}
    for record in records:
        assert len(record["top5"]) == 5 and len({t["token_id"] for t in record["top5"]}) == 5
        assert record["top5"] == sorted(record["top5"], key=lambda t: -t["logp"])
        for symbol, tid in (("</think>", 128003), ("Okay", 33413), ("<|im_end|>", 128012)):
            for token in record["top5"]:
                if token["token_id"] == tid:
                    assert math.isclose(record["logp"][symbol], token["logp"], abs_tol=1e-7)
        prompt_hashes[str(record["id"])].add(record["prompt_ids_sha256"])
    by_domain = {}
    for domain, control, symbol in (("if", 128003, "</think>"), ("math", 33413, "Okay")):
        group = [row for row in records if row["domain"] == domain]
        top1, top5 = token_counts(group, 1), token_counts(group, 5)
        catalog = {t["token_id"]: {"token": t["token"], "decoded": t["decoded"]}
                   for r in group for t in r["top5"]}
        by_domain[domain] = {
            "prompts": len(group), "tracked_control_token": control,
            "top1_token_id_counts": top1, "top5_token_id_counts": top5,
            "token_catalog": catalog, "mean_entropy_nats": mean(r["entropy_nats"] for r in group),
            "mean_control_probability": mean(math.exp(r["logp"][symbol]) for r in group),
            "geomean_control_probability": math.exp(mean(r["logp"][symbol] for r in group)),
        }
        modal, modal_n = next(iter(top1.items()))
        toplines.append(f"| {name} | {domain} | {len(group)} | {control} | {top1.get(control, 0)} | "
                        f"{top5.get(control, 0)} | {by_domain[domain]['mean_control_probability']:.3g} | "
                        f"{modal} ({modal_n}) | {by_domain[domain]['mean_entropy_nats']:.3f} |")
    data[name] = by_domain
    if "ood.jsonl" in job["sources"]:
        replay = rows(job["sources"]["ood.jsonl"]["path"])
        assert len(replay) == 512 and Counter(Counter(str(r["id"]) for r in replay).values()) == {16: 32}
        replays[name] = {(str(r["id"]), r["completion_position"], r["observed_next_token_id"]): r for r in replay}
    runtime.append(job["runtime"])
assert len(prompt_hashes) == 48 and all(len(x) == 1 for x in prompt_hashes.values())
assert set(replays) == {"MixSFT", "RL-IF"} and replays["MixSFT"].keys() == replays["RL-IF"].keys()
assert all(item == runtime[0] for item in runtime), runtime

def margin_summaries(exclude_terminal_eos):
    per_model = {}
    for name, replay in replays.items():
        prompts = defaultdict(list)
        vals = []
        for key, r in replay.items():
            if exclude_terminal_eos and key[2] == 128012 and key[1] == r["archived_response_tokens"] - 1:
                continue
            m = r["logp"]["<|im_end|>"] - r["logp"]["</think>"]
            prompts[key[0]].append(m)
            vals.append(m)
        by_prompt = {key: mean(v) for key, v in sorted(prompts.items())}
        per_model[name] = {"prompts": len(by_prompt), "positions": len(vals),
                           "mean_nats": mean(by_prompt.values()), "median_nats": median(by_prompt.values()),
                           "prompts_eos_favored": sum(v > 0 for v in by_prompt.values()),
                           "positions_eos_favored": sum(v > 0 for v in vals), "by_prompt_nats": by_prompt}
    rl_if = per_model["RL-IF"]["by_prompt_nats"]
    mixsft = per_model["MixSFT"]["by_prompt_nats"]
    assert len(rl_if) == len(mixsft) == 32 and set(rl_if) == set(mixsft)
    delta = {key: rl_if[key] - mixsft[key] for key in rl_if}
    return {"models": per_model, "rl_if_minus_mixsft": {
        "mean_nats": mean(delta.values()), "median_nats": median(delta.values()),
        "positive_prompts": sum(x > 0 for x in delta.values()), "negative_prompts": sum(x < 0 for x in delta.values()),
        "tied_prompts": sum(x == 0 for x in delta.values()), "by_prompt_nats": delta}}

primary = margin_summaries(False)
sensitivity = margin_summaries(True)
assert math.isclose(primary["rl_if_minus_mixsft"]["mean_nats"],
                    -report["replay_comparison"]["mean_rl_if_minus_mixsft_margin_nats"], abs_tol=1e-12)
(out / "supplement.json").write_text(json.dumps({
    "status": "complete", "position2_rows": 288, "replay_rows": 1024,
    "runtime": runtime[0], "position2_top_token_counts": data,
    "replay_margin_orientation": "log p(EOS) minus log p(close)", "primary": primary,
    "exclude_observed_terminal_eos_sensitivity": sensitivity}, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
ptable = []
for name, v in primary["models"].items():
    omit = sensitivity["models"][name]
    ptable.append(f"| {name} | {v['prompts']} | {v['positions']} | {v['mean_nats']:+.3f} | "
                  f"{v['median_nats']:+.3f} | {v['prompts_eos_favored']}/32 | {omit['mean_nats']:+.3f} |")
d = primary["rl_if_minus_mixsft"]
s = sensitivity["rl_if_minus_mixsft"]
rmath, rif = data["RL-Math"], data["RL-IF"]
full_c000 = data["Full C000 (seed 29)"]
weird = (
    f"Restored Full C000 puts token 104694 first on "
    f"{full_c000['if']['top1_token_id_counts'].get(104694, 0)}/32 IF and "
    f"{full_c000['math']['top1_token_id_counts'].get(104694, 0)}/16 math prompts. "
    "The token is a byte-level token, not evidence that a full natural completion would contain a literal replacement glyph."
)
cross = (
    f"RL-Math and RL-IF both rank close first on "
    f"{rmath['if']['top1_token_id_counts'].get(128003, 0)}/32 and "
    f"{rif['if']['top1_token_id_counts'].get(128003, 0)}/32 IF prompts, respectively. "
    f"On math they rank the exact ‘Okay’ token first on "
    f"{rmath['math']['top1_token_id_counts'].get(33413, 0)}/16 and "
    f"{rif['math']['top1_token_id_counts'].get(33413, 0)}/16, respectively. "
    "The observed contrast is domain-dependent behavior, not opposing teacher demands on the same IF inputs."
)
text = """# Completed full Stage 1A — forced position 2 and saved-prefix replay

**Six verified A100 jobs, 288 position-2 rows and 1,024 replay rows.** Each of six models scored the same 48 screen prompts (16 math, 32 IF). MixSFT and RL-IF also scored the same 32 archived Full C100 IF continuations at the same 16 positions per trajectory, for 512 rows per model. Coverage was verified against accepted queues, exact job attempts, terminal receipts, manifest and summary counts, pinned screen hash, common prompt-token hashes and archived replay identities. The full cohort does not pool pilots or local Stage 1B generations.

[Analyzer tables](report.md) · [Machine report](report.json) · [Complete top-token count and replay supplement](supplement.json) · [Evidence hashes](evidence-sha256.json)

## Forced position 2

The two teacher labels do not encode unconditional, opposing protocol preferences. Both teachers were tested on the same IF and math prompts; interpret the distinction as domain-dependent behavior in the tested contexts. The displayed probability is the arithmetic mean across prompts, distinct from exponentiating the mean log-probability.

The forward pass supplies the same open-think prefix before position 2. Control tokens in the table are `</think>` (128003) for IF and `Okay` (33413) for math. Top-five columns count prompts containing the exact token, not semantic variants. Entropy is full-vocabulary entropy, averaged by prompt. The raw position rows linked by the JSON report retain every ranked token, its ID and log-probability.

| Model | Domain | Prompts | Tracked ID | Tracked argmax | Tracked top 5 | Mean p(tracked) | Modal argmax ID (N) | Mean entropy (nats) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(toplines) + """

""" + cross + "\n\n" + weird + """

See the [KL table](report.md#teacher-to-target-kl) for both teacher references. Full-vocabulary teacher-to-target KL and KL after renormalizing both distributions on the teacher's top-16 support are different quantities. The support-mass columns show when the latter hides probability placed outside that set. Neither is old-to-new policy KL. This forced-prefix assay does not tell us whether a checkpoint naturally begins in the same context.

## Saved-prefix replay

Margin is **log p(EOS) minus log p(close)**, the negative of the analyzer table's convention. Positive means EOS is preferred to close, not necessarily preferred to every token. Each trajectory first contributes one mean over its positions; positions are not independent questions. The sensitivity column omits the final sampled position only when its observed next token is terminal EOS.

| Model | Trajectories | Positions | Mean margin (nats) | Median margin (nats) | Trajectory means favor EOS | Mean excluding observed terminal EOS (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(ptable) + f"""

The paired change in EOS-minus-close for **RL-IF minus MixSFT** is **{d['mean_nats']:+.3f} nats** on average (median {d['median_nats']:+.3f}; {d['positive_prompts']} positive, {d['negative_prompts']} negative, {d['tied_prompts']} tied). After omitting observed terminal-EOS positions, the paired mean is {s['mean_nats']:+.3f} nats. These are differences on the same archived model-generated prefixes. They neither establish a causal source of collapse nor identify what was in either teacher's training distribution. In particular, EOS preference on replay is not evidence of RL-IF-specific lack of support for these contexts.

Stage 1B uses separate free-generation paired prompts and is not included here. No final-test inputs were used.
"""
(out / "FULL-READOUT.md").write_text(text)
sources += [out / f for f in ("report.json", "report.md", "supplement.json", "FULL-READOUT.md", "build_readout.py")]
files = {}
for path in sorted(set(p.resolve() for p in sources)):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    files[path.relative_to(root).as_posix()] = {"bytes": path.stat().st_size, "sha256": digest}
(out/"evidence-sha256.json").write_text(json.dumps({"schema_version": 1, "path_root":"mopd-mechanistic/", "files": files},
                                                        indent=2)+"\n")
print(text)
