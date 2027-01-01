# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Losses of the renderer. All work on [-1, 1] images."""
import torch
import torch.nn.functional as F
from torch import nn

from . import settings

MOUTH = 96   # side of the square around the mouth used for the perceptual loss
FACE = 160   # side of the square the discriminator judges: lips, cheeks, jaw line and chin


def pyramid(x, levels: int = 3):
    """Laplacian bands, finest first."""
    bands = []
    for _ in range(levels):
        small = F.avg_pool2d(x, 2)
        bands.append(x - F.interpolate(small, scale_factor=2, mode="bilinear", align_corners=False))
        x = small
    return bands


def detail(pred, real, weight):
    total = 0
    for a, b in zip(pyramid(pred), pyramid(real)):
        w = F.adaptive_avg_pool2d(weight, a.shape[-2:])
        total = total + ((a - b).abs() * w).sum() / (w.sum() * 3)
    return total


def weighted_l1(pred, real, weight):
    return ((pred - real).abs() * weight).sum() / (weight.sum() * 3)


def temporal(pred, real, weight):
    """Frame-to-frame change must match the real one. Batches hold consecutive pairs."""
    change = (pred[1::2] - pred[::2]) - (real[1::2] - real[::2])
    w = weight[::2]
    return (change.abs() * w).sum() / (w.sum() * 3)


def mouth_boxes(maps, side: int = MOUTH):
    """Top-left corners of a square centred on the lips, from the outer-lip map."""
    lips = (maps[:, 0] > 0).float()
    grid = torch.arange(maps.shape[-1], device=maps.device).float()
    total = lips.sum((1, 2)).clamp(min=1)
    cx, cy = (lips.sum(1) * grid).sum(1) / total, (lips.sum(2) * grid).sum(1) / total
    return [(int(min(max(y - side / 2, 0), settings.SIZE - side)), int(min(max(x - side / 2, 0), settings.SIZE - side)))
            for x, y in zip(cx.tolist(), cy.tolist())]


def cut(images, boxes, side: int = MOUTH):
    return torch.stack([im[:, y:y + side, x:x + side] for im, (y, x) in zip(images, boxes)])


class Perceptual(nn.Module):
    """Distance in the first stages of the Stable Diffusion VAE encoder. Used in training only."""

    def __init__(self, folder):
        super().__init__()
        from diffusers import AutoencoderKL
        encoder = AutoencoderKL.from_pretrained(folder, low_cpu_mem_usage=False).encoder
        self.stem, self.blocks = encoder.conv_in, nn.ModuleList(list(encoder.down_blocks)[:2])
        self.requires_grad_(False)

    def forward(self, pred, real):
        a, b, total = self.stem(pred.flip(1)), self.stem(real.flip(1)), 0  # BGR -> RGB
        for block in self.blocks:
            a, b = block(a), block(b.detach())
            norm = b.pow(2).mean(1, keepdim=True).sqrt() + 1e-3
            total = total + ((a - b) / norm).abs().mean()
        return total


def d_loss(real, fake):
    return F.relu(1 - real).mean() + F.relu(1 + fake).mean()


def feature_match(real, fake):
    return sum((a - b.detach()).abs().mean() for a, b in zip(fake, real)) / len(real)
