# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Renderer inputs, shared by training and rendering so the two can never differ."""
import numpy as np
import torch
from torch.utils.data import IterableDataset

from . import settings, shape

CHANNELS = 13                                                    # 3 face + 1 hole + 3 maps + 2 x 3 references
CONDITION = settings.COMPONENTS * (2 * settings.CONTEXT + 1)


def window(codes, index) -> np.ndarray:
    """Codes of the neighbouring frames, flattened. (CONDITION,)"""
    rows = np.clip(np.arange(index - settings.CONTEXT, index + settings.CONTEXT + 1), 0, len(codes) - 1)
    return codes[rows].reshape(-1).astype(np.float32)


def reference_pools(lower, valid):
    """Frames with a shut mouth and frames with a wide-open mouth."""
    gap = np.where(valid, shape.opening(lower), np.nan)
    low, high = np.nanpercentile(gap, [12, 93])
    return np.flatnonzero(gap <= low), np.flatnonzero(gap >= high)


def assemble(crop, lower, posed, drop, references) -> np.ndarray:
    """(CHANNELS, size, size) uint8. The hole is painted mid-grey."""
    hole = shape.hole(posed, drop)
    face = crop.copy()
    face[hole > 0] = 128
    return np.concatenate([face, hole[..., None], shape.maps(lower), *references], 2).transpose(2, 0, 1)


def to_float(batch: torch.Tensor) -> torch.Tensor:
    return batch.float() / 127.5 - 1


class Clip:
    """One prepared clip. The crops stay on disk and are read as needed."""

    def __init__(self, folder, stem, model):
        with np.load(folder / f"{stem}.npz") as data:
            self.codes, self.valid, points = data["codes"], data["valid"], data["points"].astype(np.float64)
        self.crops = np.load(folder / f"{stem}.npy", mmap_mode="r")
        self.lower, self.posed = model.decode(self.codes, points), model.posed(points)
        self.shut, self.open = reference_pools(self.lower, self.valid)
        self.drop = model.drop
        self.starts = np.flatnonzero(self.valid[:-1] & self.valid[1:])    # both frames of a pair show a face

    def __len__(self):
        return len(self.crops)

    def references(self, shut, wide):
        return np.asarray(self.crops[shut]), np.asarray(self.crops[wide])

    def sample(self, index, references):
        crop = np.asarray(self.crops[index])
        return (assemble(crop, self.lower[index], self.posed[index], self.drop, references),
                crop.transpose(2, 0, 1), window(self.codes, index))


class Pairs(IterableDataset):
    """Endless batches of consecutive frame pairs from random training clips."""

    def __init__(self, project, stems, pairs: int, seed: int = 0):
        self.project, self.stems, self.pairs, self.seed = project, stems, pairs, seed

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker else 0])
        model = shape.ShapeModel.load(self.project.shape_file)
        clips = [Clip(self.project.crops_dir, s, model) for s in self.stems]
        weights = np.array([len(c.starts) for c in clips], float)
        while True:
            rows = []
            for k in rng.choice(len(clips), self.pairs, p=weights / weights.sum()):
                clip = clips[k]
                first = int(rng.choice(clip.starts))
                refs = clip.references(rng.choice(clip.shut), rng.choice(clip.open))
                rows += [clip.sample(first, refs), clip.sample(first + 1, refs)]
            yield tuple(torch.from_numpy(np.stack(x)) for x in zip(*rows))
