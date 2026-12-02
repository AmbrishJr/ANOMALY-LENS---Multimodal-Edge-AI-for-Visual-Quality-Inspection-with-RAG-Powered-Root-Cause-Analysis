"""Pick the compute device: CUDA (DGX Spark / NVIDIA) > MPS (Apple) > CPU.
Override with the DEVICE env var, e.g. DEVICE=cpu or DEVICE=0."""
import os


def pick_device():
    env = os.getenv("DEVICE", "").strip()
    if env:
        return int(env) if env.isdigit() else env
    import torch
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
