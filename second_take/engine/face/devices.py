# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Which processor to run on."""
import torch


def pick(name: str | None = None) -> torch.device:
    """The named device, or the best one present: Apple GPU, then CUDA (untested), then CPU."""
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
