# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Train audio -> mouth motion. Small enough for minutes; keeps the best checkpoint on held-out clips."""
import os
import time

import numpy as np
import torch

from . import settings, shape
from .nets import MotionNet

WINDOW = 120   # frames per training window
torch.backends.mkldnn.enabled = False   # its CPU LSTM fails on whole-clip sequences (seen with torch 2.16)


def load_clip(path, project):
    """(audio features at twice the frame rate, mouth codes), cut to the same length."""
    with np.load(project.crops_dir / f"{path.stem}.npz") as data:
        codes = data["codes"]
    audio = np.load(project.audio_dir / f"{path.stem}.npy").astype(np.float32)
    n = min(len(codes), len(audio) // 2)
    return torch.from_numpy(audio[: 2 * n]), torch.from_numpy(codes[:n])


def batch_of(clips, size, rng, shift_noise=0.02):
    weights = np.array([len(c) for _, c in clips], float)
    xs, ys = [], []
    for k in rng.choice(len(clips), size, p=weights / weights.sum()):
        audio, codes = clips[k]
        start = int(rng.integers(0, max(1, len(codes) - WINDOW)))
        x, y = audio[2 * start: 2 * (start + WINDOW)], codes[start: start + WINDOW]
        pad = WINDOW - len(y)
        if pad > 0:
            x, y = torch.cat([x, x[-1:].repeat(2 * pad, 1)]), torch.cat([y, y[-1:].repeat(pad, 1)])
        xs.append(x), ys.append(y)
    x = torch.stack(xs)
    return x + shift_noise * x.std() * torch.randn_like(x), torch.stack(ys)


def objective(pred, true, scale, lips):
    weight = scale / scale[0]
    error = (pred - true) * weight
    speed = error[:, 1:] - error[:, :-1]
    gap = (pred - true) @ lips
    return error.abs().mean() * 5 + 2 * speed.abs().mean() * 5 + 0.05 * gap.abs().mean()


@torch.no_grad()
def score(net, clips, lips, device) -> dict:
    """Mean over clips of the correlation of mouth opening and width, and the amplitude ratio."""
    net.eval()
    rows = []
    for audio, codes in clips:
        curve = (net(audio[None].to(device))[0].cpu() @ lips).numpy()
        real = (codes @ lips).numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            rows.append([np.corrcoef(curve[:, 0], real[:, 0])[0, 1], np.corrcoef(curve[:, 1], real[:, 1])[0, 1],
                         curve[:, 0].std() / real[:, 0].std()])
    net.train()
    mean = np.nan_to_num(np.array(rows)).mean(0).round(3).tolist()      # a silent clip has no correlation
    return dict(zip(("open_r", "wide_r", "amplitude"), mean))


def train(project, seed: int, device, steps: int = 1500, batch: int = 24, lr: float = 1e-3, every: int = 150,
          tick=lambda share: None) -> None:
    """One network. Its file appears once training is complete, so an interrupted seed simply starts again."""
    target = project.motion_file(seed)
    model = shape.ShapeModel.load(project.shape_file)
    if target.exists():
        found = torch.load(target, map_location="cpu", weights_only=True)
        model.check(found["stamp"], target)
        project.check_trained_on(found["clips"], target)
        tick(1)
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training = [load_clip(p, project) for p in project.training_clips()]
    test, *held = [load_clip(project.clip(s), project) for s in project.holdout()]     # test: reported, never selected on
    lips = torch.tensor(shape.readout(model), dtype=torch.float32)
    scale = torch.tensor(model.scale, dtype=torch.float32, device=device)
    inputs = training[0][0].shape[1]
    net = MotionNet(inputs, settings.COMPONENTS).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps, pct_start=0.1)
    best, begun, part = -np.inf, time.time(), target.with_suffix(".part")
    for step in range(1, steps + 1):
        x, y = batch_of(training, batch, rng)
        loss = objective(net(x.to(device)), y.to(device), scale, lips.to(device))
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        tick(step / steps)
        if step % every and step != steps:
            continue
        result = score(net, held, lips, device)
        print(f"seed {seed} step {step} loss {loss.item():.3f} held-out {result} test {score(net, [test], lips, device)} "
              f"{time.time() - begun:.0f}s", flush=True)
        if result["open_r"] + result["wide_r"] > best:
            best = result["open_r"] + result["wide_r"]
            torch.save({"net": net.state_dict(), "inputs": inputs, "score": result, "stamp": model.stamp,
                        "clips": [p.stem for p in project.training_clips()]}, part)
    os.replace(part, target)
