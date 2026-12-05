"""Attention backend choices for the NVIDIA and ROCm experiment runtimes."""
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def attention_backends(policy, *, generation):
    if policy != "auto":
        return [{
            "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "math": SDPBackend.MATH,
        }[policy]]
    if torch.version.hip:
        # Let HIP choose kernels that support the mask and GPU architecture.
        return None
    backends = [SDPBackend.FLASH_ATTENTION]
    if generation:
        backends.append(SDPBackend.EFFICIENT_ATTENTION)
        if hasattr(SDPBackend, "CUDNN_ATTENTION"):
            backends.append(SDPBackend.CUDNN_ATTENTION)
    return backends


def attention_context(backends):
    return nullcontext() if backends is None else sdpa_kernel(backends=backends)
