"""Extra training on exactly the pictures of one video (60 %) mixed with the other clips (40 %), so skin, beard and teeth fit it best."""
import time
from pathlib import Path

import numpy as np
import torch

from . import events
from .face import faces, losses, models, prepare, shape
from .face import train_renderer as trainer
from .face.project import Project

_RATE, _CRITIC_RATE = 1.5e-4, 2e-4


def train(project: Project, guide: Path, home: Path, device, steps: int, tick=lambda share, left=None: None) -> Path:
    """Returns the renderer for this one video. Stop is answered between two steps, after saving."""
    out, own = home / "renderer.pt", Project.at(home / "polish", project.models)
    own.crops_dir.mkdir(parents=True, exist_ok=True)
    others = [p.stem for p in project.training_clips()]
    for link, real in [(own.shape_file, project.shape_file)] + [(own.crops_dir / f"{s}{e}", project.crops_dir / f"{s}{e}") for s in others for e in (".npy", ".npz")]:
        if not link.exists():
            link.symlink_to(real)
    prepare.write_crops(guide, own)
    model = shape.ShapeModel.load(own.shape_file)
    length = lambda stem: len(np.load(own.crops_dir / f"{stem}.npy", mmap_mode="r"))
    stems = [guide.stem] * max(1, round(1.5 * sum(map(length, others)) / length(guide.stem))) + others
    state = trainer.State(device, _RATE, model, project)
    state.load(project.renderer_file, device)
    state.step = 0
    if out.exists():
        known = torch.load(out, map_location=device, weights_only=True)
        for name in trainer.State._PARTS:
            getattr(state, name).load_state_dict(known[name])
        state.step = known["step"]
    if state.step >= steps:
        return out
    loader = trainer.batches(own, stems, 3, 777 + state.step, 2)
    perceptual = losses.Perceptual(models.require(project.models, "sd-vae-ft-mse")).to(device)
    held, begun, first = [faces.Clip(own.crops_dir, guide.stem, model)], time.time(), state.step
    with events.patiently():
        while state.step < steps:
            for optimiser, rate in ((state.opt, _RATE), (state.opt_d, _CRITIC_RATE)):
                for group in optimiser.param_groups:
                    group["lr"] = rate * max(0.05, 1 - 0.95 * state.step / steps)
            trainer.train_step(state, next(loader), perceptual, device, 0.3)
            done = state.step - first
            if done % 10 == 0:
                tick(state.step / steps, (steps - state.step) * (time.time() - begun) / done if done >= 100 else None)
            if state.step % 1000 == 0 or state.step == steps:
                state.save(out)
                print("polish", state.step, trainer.validate(state.ema, held, device, home / "polish.jpg"), flush=True)
            if events.asked():
                state.save(out)
                events.pause_here()
    return out
