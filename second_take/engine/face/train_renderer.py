# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Train the picture network that draws the lower face. Goes on from the last checkpoint."""
import copy
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import events
from . import faces, losses, models, settings, shape
from .nets import Discriminator, Renderer


CRITIC_CHANNELS = 2 * 3 * 2 + 3   # two frames, their fine detail, and the shape maps
_DETAIL_GAIN = 6.0


def compose(net, x, cond):
    """Generated pixels inside the hole, original pixels elsewhere."""
    hole = (x[:, 3:4] > -1).float()      # every pixel painted grey, including the soft edge
    return x[:, :3] * (1 - hole) + net(x, cond) * hole, hole


class State:
    """Networks, optimisers and the step count: everything a checkpoint holds."""

    def __init__(self, device, lr, model, project):
        self.model, self.project = model, project
        self.clips = [p.stem for p in project.training_clips()]
        self.net = Renderer(faces.CHANNELS, faces.CONDITION, settings.WIDTHS).to(device)
        self.ema = copy.deepcopy(self.net).requires_grad_(False)
        self.critic = Discriminator(CRITIC_CHANNELS).to(device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr, betas=(0.9, 0.99), weight_decay=1e-3)
        self.opt_d = torch.optim.AdamW(self.critic.parameters(), 4e-4, betas=(0.5, 0.99))
        self.step = 0

    _PARTS = ("net", "ema", "critic", "opt", "opt_d")

    def save(self, path):
        data = {k: getattr(self, k).state_dict() for k in self._PARTS} | {
            "step": self.step, "stamp": self.model.stamp, "clips": self.clips}
        torch.save(data, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)

    def load(self, path, device):
        data = torch.load(path, map_location=device, weights_only=True)
        self.model.check(data["stamp"], path)
        self.project.check_trained_on(data["clips"], path)
        for k in self._PARTS:
            getattr(self, k).load_state_dict(data[k])
        self.step = data["step"]

    @torch.no_grad()
    def average(self, decay):
        decay = min(decay, (1 + self.step) / (10 + self.step))
        torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), 1 - decay)


def critic_view(images, maps, boxes):
    """Consecutive lower-face crops stacked with the first frame's shape maps: (pairs, CRITIC_CHANNELS, FACE, FACE)."""
    crops, shapes = (losses.cut(v, boxes, losses.FACE) for v in (images, maps))
    fine = _DETAIL_GAIN * losses.pyramid(crops, 1)[0]            # without this the critic never notices softness
    return torch.cat([crops[::2], crops[1::2], fine[::2], fine[1::2], shapes[::2]], 1)


def train_step(state, batch, perceptual, device, adversarial: float):
    x, real, cond = (t.to(device) for t in batch)
    x, real = faces.to_float(x), faces.to_float(real)
    cond = cond + 0.03 * torch.randn_like(cond)
    fake, hole = compose(state.net, x, cond)
    lips = (x[:, 4:5] + 1) / 2
    weight = hole * (1 + 4 * lips)
    boxes = losses.mouth_boxes(x[:, 4:7])
    boxes = [boxes[i // 2 * 2] for i in range(len(boxes))]       # same window for both frames of a pair
    parts = {"l1": 4 * losses.weighted_l1(fake, real, weight), "detail": 4 * losses.detail(fake, real, weight),
             "time": 4 * losses.temporal(fake, real, weight),
             "perc": 0.5 * perceptual(losses.cut(fake, boxes), losses.cut(real, boxes))}
    if adversarial:
        wide = losses.mouth_boxes(x[:, 4:7], losses.FACE)
        wide = [wide[i // 2 * 2] for i in range(len(wide))]
        view_real, view_fake = (critic_view(v, x[:, 4:7], wide) for v in (real, fake))
        score_real, score_fake = state.critic(view_real)[0], state.critic(view_fake.detach())[0]
        parts["critic"] = losses.d_loss(score_real, score_fake)
        state.opt_d.zero_grad()
        parts["critic"].backward()
        state.opt_d.step()
        state.critic.requires_grad_(False)
        with torch.no_grad():
            target = state.critic(view_real)[1]
        score, found = state.critic(view_fake)
        parts["adv"] = -adversarial * score.mean()
        parts["match"] = 10 * adversarial * losses.feature_match(target, found)
        state.critic.requires_grad_(True)
    total = sum(v for k, v in parts.items() if k != "critic")
    state.opt.zero_grad()
    total.backward()
    torch.nn.utils.clip_grad_norm_(state.net.parameters(), 1.0)
    state.opt.step()
    state.step += 1
    state.average(0.998)
    return {k: v.detach() for k, v in parts.items()}


@torch.no_grad()
def validate(net, clips, device, path, frames=6):
    """Held-out clips redrawn from their own mouth shapes. Saves a sheet: real frames above generated ones."""
    rows, sharp, error, change = [], [], [], []
    for clip in clips:
        refs = clip.references(clip.shut[len(clip.shut) // 2], clip.open[len(clip.open) // 2])
        picks = np.linspace(20, len(clip) - 20, frames).astype(int)
        picks = np.stack([picks, picks + 1], 1).reshape(-1)
        x, real, cond = (torch.from_numpy(np.stack(v)) for v in zip(*(clip.sample(i, refs) for i in picks)))
        x, real = faces.to_float(x).to(device), faces.to_float(real).to(device)
        fake, hole = compose(net, x, cond.to(device))
        boxes = losses.mouth_boxes(x[:, 4:7])
        a, b = losses.cut(fake, boxes), losses.cut(real, boxes)
        lap = [cv2.Laplacian(cv2.cvtColor(((i.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8),
                                          cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for v in (a, b) for i in v]
        sharp.append(np.median(np.array(lap[:len(a)]) / np.array(lap[len(a):])))
        error.append(losses.weighted_l1(fake, real, hole).item() * 127.5)
        change.append(losses.temporal(fake, real, hole).item() * 127.5)
        rows.append(torch.cat(list(torch.cat([real[::2], fake[::2]], 2)), 2))
    sheet = torch.cat(rows[:3], 1).permute(1, 2, 0).cpu().numpy()
    cv2.imwrite(str(path), ((sheet + 1) * 127.5).clip(0, 255).astype(np.uint8))
    return {"l1": round(float(np.mean(error)), 2), "sharp": np.round(sharp, 2).tolist(),
            "change": round(float(np.mean(change)), 2)}


def batches(project, stems, pairs: int, seed: int, workers: int):
    extra = {"prefetch_factor": 4, "persistent_workers": True} if workers else {}
    return iter(DataLoader(faces.Pairs(project, stems, pairs, seed=seed), batch_size=None, num_workers=workers, **extra))


def train(project, device, steps: int, pairs: int = 3, lr: float = 3e-4, critic_from: int = 2500, adversarial: float = 0.3,
          every: int = 500, workers: int = 2, tick=lambda share, left=None: None) -> int:
    """Train up to `steps` and return the steps reached. A checkpoint and a preview sheet are written every `every` steps.
    Stop is answered between two steps, after saving."""
    model, last = shape.ShapeModel.load(project.shape_file), project.renderer_file
    project.renderer_dir.mkdir(parents=True, exist_ok=True)
    state = State(device, lr, model, project)
    if last.exists():
        state.load(last, device)
        print(f"continuing from step {state.step}", flush=True)
    if state.step >= steps:
        return state.step
    held = [faces.Clip(project.crops_dir, s, model) for s in project.holdout()]
    loader = batches(project, state.clips, pairs, state.step, workers)
    perceptual = losses.Perceptual(models.require(project.models, "sd-vae-ft-mse")).to(device)
    begun, first = time.time(), state.step
    with events.patiently():
        while state.step < steps:
            rate = lr * min(1, state.step / 200) * (1 - 0.9 * state.step / steps)
            for group in state.opt.param_groups:
                group["lr"] = rate
            parts = train_step(state, next(loader), perceptual, device, adversarial * (state.step >= critic_from))
            if state.step % 10 == 0:
                done = state.step - first
                tick(state.step / steps, (steps - state.step) * (time.time() - begun) / done if done >= 100 else None)
            if state.step % 50 == 0:
                print(state.step, {k: round(v.item(), 3) for k, v in parts.items()},
                      f"{(state.step - first) / (time.time() - begun):.2f} steps/s", flush=True)
            if state.step % every == 0 or state.step == steps:
                state.save(last)
                sheet = project.renderer_dir / f"{state.step:06d}.jpg"
                print("held-out", state.step, validate(state.ema, held, device, sheet), flush=True)
            if events.asked():
                state.save(last)
                print(f"stopped at step {state.step} and saved", flush=True)
                events.pause_here()
    return state.step
