import os
import torch


def require_device():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one available GPU UUID")
    if "A100" not in torch.cuda.get_device_name():
        raise SystemExit("The benchmark protocol and MFU estimates require an A100")
    return visible
