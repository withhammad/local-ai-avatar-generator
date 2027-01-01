# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Voice -> mouth shapes -> repainted lower face, and the way back into the picture."""

import cv2
import numpy as np
import torch

from . import align, audio, faces, media, settings, shape
from .nets import MotionNet, Renderer
from .train_renderer import compose

_FADE = 4   # crop pixels. The fade ends about 2 x this inside the hole: the upper lip starts soon after


def predict_codes(voiceover, project, model, device) -> np.ndarray:
    """Mouth shape per video frame, averaged over the motion networks."""
    checkpoints = project.motion_files()
    if not checkpoints:
        raise ValueError(f"no motion network in {project.root}: train the avatar first")
    sound = audio.features(voiceover, *audio.load_whisper(project, device), device).astype(np.float32)
    sound = torch.from_numpy(sound[: len(sound) // 2 * 2])[None].to(device)
    total = 0
    for path in checkpoints:
        data = torch.load(path, map_location=device, weights_only=True)
        model.check(data["stamp"], path)
        net = MotionNet(data["inputs"], settings.COMPONENTS).to(device).eval()
        net.load_state_dict(data["net"])
        with torch.no_grad():
            total = total + net(sound)[0].cpu().numpy()
    return total / len(checkpoints)


def load_renderer(path, model, device) -> Renderer:
    if not path.exists():
        raise ValueError(f"{path} is missing: train the avatar first")
    data = torch.load(path, map_location=device, weights_only=True)
    model.check(data["stamp"], path)
    net = Renderer(faces.CHANNELS, faces.CONDITION, settings.WIDTHS).to(device).eval()
    net.load_state_dict(data["ema"])
    return net


def pick_references(source, matrix, lower, valid):
    """One shut and one open mouth from the source clip, both as close to frontal as the clip allows."""
    turn = np.abs(lower[:, shape.LOWER.index(2), 0] - settings.SIZE / 2)
    chosen = [pool[np.argmin(turn[pool])] for pool in faces.reference_pools(lower, valid)]
    return [align.crop(media.frame_at(source, int(i)), matrix[i]) for i in chosen]


def fade(hole) -> np.ndarray:
    """Blend weight 0..1: zero outside the hole and on the crop border, one from about 8 px inside."""
    inside = hole.copy()
    inside[[0, -1]] = 0
    inside[:, [0, -1]] = 0
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8), iterations=_FADE)
    return cv2.GaussianBlur(inside.astype(np.float32) / 255, (0, 0), _FADE / 2.4)


def paste(frame, generated, alpha, matrix) -> np.ndarray:
    """Blend the crop back at its exact sub-pixel place. `alpha` is 1 where the new picture counts."""
    inverse = cv2.invertAffineTransform(matrix)
    size = settings.SIZE - 1
    corners = np.array([[0, 0], [size, 0], [0, size], [size, size]]) @ inverse[:, :2].T + inverse[:, 2]
    x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(corners.max(0)).astype(int) + 1, (frame.shape[1], frame.shape[0]))
    shifted = inverse.copy()
    shifted[:, 2] -= (x0, y0)
    target = (int(x1 - x0), int(y1 - y0))
    face = cv2.warpAffine(generated, shifted, target, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(alpha, shifted, target, flags=cv2.INTER_LINEAR)[..., None]
    patch = frame[y0:y1, x0:x1].astype(np.float32)
    out = frame.copy()
    out[y0:y1, x0:x1] = np.round(np.clip(patch * (1 - alpha) + face * alpha, 0, 255)).astype(np.uint8)
    return out


@torch.no_grad()
def repaint(net, stacks, nearby, device) -> np.ndarray:
    x = faces.to_float(torch.from_numpy(np.stack(stacks))).to(device)
    images = compose(net, x, torch.from_numpy(nearby).to(device))[0]
    return ((images + 1) * 127.5).permute(0, 2, 3, 1).cpu().numpy()
