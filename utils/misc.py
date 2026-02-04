# utils/misc.py
import torch

def nested_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    elif isinstance(batch, list):
        return [nested_to_device(b, device) for b in batch]
    elif isinstance(batch, dict):
        return {k: nested_to_device(v, device) for k, v in batch.items()}
    else:
        return batch
