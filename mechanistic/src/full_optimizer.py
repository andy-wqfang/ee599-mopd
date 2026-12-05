"""AdamW with persistent FP32 master weights and bounded working space."""
from collections import defaultdict
import math

import torch
from torch.optim.adamw import adamw


class MasterAdamW:
    """Step FP32 weights on CPU or GPU and refresh the BF16 working copy."""

    def __init__(self, parameters, *, lr, placement, parameter_names=None):
        params = list(parameters)
        self.param_groups = [{"params": params, "lr": lr}]
        self.parameter_names = (tuple(parameter_names) if parameter_names is not None
                                else tuple(str(i) for i in range(len(params))))
        if len(self.parameter_names) != len(params) or len(set(self.parameter_names)) != len(params):
            raise ValueError("MasterAdamW requires unique names for each parameter")
        self.device = torch.device("cpu" if placement == "cpu" else "cuda:0")
        self.states = defaultdict(list)

    def zero_grad(self, *, set_to_none):
        if not set_to_none:
            raise ValueError("MasterAdamW requires set_to_none=True")
        for parameter in self.param_groups[0]["params"]:
            parameter.grad = None

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        for index, parameter in enumerate(group["params"]):
            if parameter.grad is None:
                continue
            value = parameter.detach().view(-1)
            gradient = parameter.grad.detach().view(-1)
            shards = self.states[index]
            for part, offset in enumerate(range(0, value.numel(), 8_388_608)):
                weights = value[offset:offset + 8_388_608]
                grad = gradient[offset:offset + weights.numel()].to(self.device, dtype=torch.float32)
                if part == len(shards):
                    master = weights.to(self.device, dtype=torch.float32, copy=True)
                    shards.append((master, torch.zeros_like(master), torch.zeros_like(master),
                                   torch.tensor(0.0, device="cpu")))
                master, momentum, variance, counter = shards[part]
                adamw([master], [grad], [momentum], [variance], [], [counter],
                      foreach=False, fused=False, capturable=False, differentiable=False,
                      amsgrad=False, beta1=0.9, beta2=0.999, lr=group["lr"],
                      weight_decay=0.0, eps=1e-8, maximize=False)
                weights.copy_(master)

    def parameter_layout(self):
        return [(name, tuple(parameter.shape), str(parameter.dtype))
                for name, parameter in zip(self.parameter_names, self.param_groups[0]["params"])]

    def state_dict(self):
        return {"lr": self.param_groups[0]["lr"], "states": dict(self.states),
                "parameter_layout": self.parameter_layout(), "placement": self.device.type}

    def load_state_dict(self, state_dict):
        group = self.param_groups[0]
        if state_dict.get("parameter_layout") != self.parameter_layout():
            raise ValueError("MasterAdamW checkpoint parameter order, names, shapes, or dtypes differ")
        if state_dict.get("placement") != self.device.type:
            raise ValueError("MasterAdamW checkpoint optimizer placement differs")
        if state_dict.get("lr") != group["lr"]:
            raise ValueError("MasterAdamW checkpoint learning rate differs")
        states = state_dict["states"]
        for index, shards in states.items():
            if type(index) is not int or not 0 <= index < len(group["params"]):
                raise ValueError("MasterAdamW checkpoint contains an invalid parameter index")
            size = group["params"][index].numel()
            if len(shards) != len(range(0, size, 8_388_608)):
                raise ValueError("MasterAdamW checkpoint contains the wrong shard count")
            for offset, (master, moment, variance, counter) in zip(range(0, size, 8_388_608), shards):
                shape = (min(size - offset, 8_388_608),)
                if any(t.shape != shape or t.dtype != torch.float32 for t in (master, moment, variance)):
                    raise ValueError("MasterAdamW checkpoint contains an invalid FP32 shard")
                if counter.ndim != 0 or counter.dtype != torch.float32:
                    raise ValueError("MasterAdamW checkpoint contains an invalid step counter")
                step = float(counter)
                if not math.isfinite(step) or step <= 0 or not step.is_integer():
                    raise ValueError("MasterAdamW checkpoint contains an invalid step count")
        self.states = defaultdict(list, {
            index: [(master.to(self.device), moment.to(self.device), variance.to(self.device), counter.cpu())
                    for master, moment, variance, counter in shards]
            for index, shards in states.items()
        })
