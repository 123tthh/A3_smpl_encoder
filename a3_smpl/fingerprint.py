"""Stable per-tensor byte digests for offline training audits."""
import hashlib
import torch


def tensor_shas(tensors):
    result = []
    for tensor in tensors:
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        result.append(hashlib.sha256(data.numpy().tobytes()).hexdigest())
    return result
