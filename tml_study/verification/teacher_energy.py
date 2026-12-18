"""Recompute teacher delta energy from the three local BF16 checkpoints.

Only transformer attention and MLP projections are included. For the two layer
18 examples, diagonalize the smaller Gram matrix to measure top-16 shares.
"""
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

MODELS = Path("mopd-pilot/models")
DEST = Path(__file__).parent / "teacher_energy.csv"
LAYERS = [18] + [i for i in range(36) if i != 18]
PROJECTIONS = {"self_attn": ["k", "o", "q", "v"], "mlp": ["down", "gate", "up"]}


class Checkpoint:
    def __init__(self, stack, name):
        self.header = {}
        for path in (MODELS / name).glob("model*.safetensors"):
            f = stack.enter_context(path.open("rb"))
            n = int.from_bytes(f.read(8), "little")
            metadata = json.loads(f.read(n))
            for key, entry in metadata.items():
                if key != "__metadata__":
                    self.header[key] = (f, f.tell(), entry)

    def read(self, key):
        f, start, entry = self.header[key]
        assert entry["dtype"] == "BF16"
        a, b = entry["data_offsets"]
        f.seek(start + a)
        bits = np.fromfile(f, dtype="<u2", count=(b-a)//2).astype("<u4")
        bits <<= 16
        return bits.view("<f4").reshape(entry["shape"])


def compute():
    with ExitStack() as stack:
        student = Checkpoint(stack, "student")
        teachers = {name: Checkpoint(stack, name) for name in ("math_teacher", "if_teacher")}
        for layer in LAYERS:
            for group, modules in PROJECTIONS.items():
                for module in modules:
                    key = f"model.layers.{layer}.{group}.{module}_proj.weight"
                    base = student.read(key)
                    for name, teacher in teachers.items():
                        delta = teacher.read(key)
                        delta -= base
                        energy = np.einsum("ij,ij->", delta, delta, dtype=np.float64)
                        share = ""
                        if layer == 18 and module in {"q", "down"}:
                            values = np.linalg.eigvalsh(delta @ delta.T)
                            share = round(float(100 * np.sum(values[-16:], dtype=np.float64) / energy), 4)
                        yield dict(layer=layer, teacher=name, group=group, module=module,
                                   elements=delta.size, delta_frob_sq=energy, top16_pct=share)
            if layer == 18 or (layer + 1) % 6 == 0:
                print("Completed layer", layer, flush=True)


if __name__ == "__main__":
    rows = list(compute())
    for name in ("math_teacher", "if_teacher"):
        selected = [r for r in rows if r["teacher"] == name]
        assert len(selected) == 252
        def total(group, column):
            return sum(r[column] for r in selected if r["group"] == group)

        mlp = total("mlp", "delta_frob_sq")
        attn = total("self_attn", "delta_frob_sq")
        per_weight_ratio = mlp / attn * total("self_attn", "elements") / total("mlp", "elements")
        print(name, "MLP", mlp, "Attention", attn, "MLP %", 100*mlp/(mlp+attn),
              "per weight ratio", per_weight_ratio)
        print([(r["module"], r["top16_pct"]) for r in selected if r["top16_pct"]])
    with DEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["layer"]))
