"""Verify the saved 38 training traces behind the 41-model evaluation."""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
MECH = Path('mopd-mechanistic')
dirs = [*Path('mopd-tml-study/results/runs').glob('*/status.json'),
        *MECH.glob('runs-lora-study/*/status.json'),
        *MECH.glob('host-logs/controller/train-*/metadata/status.json')]
paths = {json.loads(p.read_text())['run_id']: p for p in dirs}
with (HERE / 'model_scores.csv').open() as f:
    wanted = [r['model_id'] for r in csv.DictReader(f) if r['group'] not in {'teacher', 'baseline'}]
with (MECH / 'data/dev.jsonl').open() as f:
    dev = {r['id'] for r in map(json.loads, f)}
rows, schedule = [], []
for mid in wanted:
    path = paths[mid]
    status = json.loads(path.read_text())
    with (path.parent / 'training.jsonl').open() as f:
        log = list(map(json.loads, f))
    rollouts = [r for r in log if r['event'] == 'rollout']
    steps = [r for r in log if r['event'] == 'optimizer_step']
    ids = [r['id'] for r in rollouts]
    assert len(set(ids)) == len(ids) == 256 and not set(ids) & dev
    if not schedule:
        schedule = ids
    assert ids == schedule and len(steps) == status['optimizer_steps'] == 32
    assert status['completed_rollout_batches'] == 8 and status['status'] == 'complete'
    assert all(n == 16 for n in Counter((r['batch'], r['domain']) for r in rollouts).values())
    assert all(r['teacher'] == status['teacher_by_prompt_domain'][r['domain']] for r in rollouts)
    probes = {x['id'] for event in log if event['event'] == 'fixed_position2_probe'
              for x in event['rows']}
    lr, = {s['learning_rate'] for s in steps}
    vals = dict(model_id=mid, lr=lr, gpu=status['hardware']['gpu'],
                optimizer=status['optimizer_placement'], steps=len(steps), prompts=len(ids),
                dev_probe_ids=len(probes & dev), tokens=sum(r['response_tokens'] for r in rollouts),
                math_at_2048=sum(r['domain']=='math' and r['response_tokens']==2048 for r in rollouts),
                if_at_1024=sum(r['domain']=='if' and r['response_tokens']==1024 for r in rollouts),
                torch_peak_allocated_gib=round(max(r.get('peak_allocated_gib',0) for r in log),2),
                torch_peak_reserved_gib=round(max(r.get('peak_reserved_gib',0) for r in log),2),
                elapsed_s=round(status['elapsed_seconds'],1), metadata_dir=str(path.parent))
    rows.append(vals)
assert len(rows) == 38
print('Matched 256-prompt schedules', len(rows), Counter(r['gpu'] for r in rows))
print('Total token range', min(r['tokens'] for r in rows), max(r['tokens'] for r in rows))
with (HERE / 'training_check.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
