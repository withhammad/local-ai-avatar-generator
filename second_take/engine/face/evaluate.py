# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Measure a render against real footage of the same words, and lay their mouths side by side."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import align, landmarks, media, shape

_LAG = 6            # frames searched either way
_TILE = 256


def mouth_open(points) -> np.ndarray:
    """Inner-lip gap divided by the distance between the outer eye corners."""
    return np.linalg.norm(points[:, 14] - points[:, 13], axis=-1) / align.eye_span(points)


def mouth_wide(points) -> np.ndarray:
    return np.linalg.norm(points[:, 291] - points[:, 61], axis=-1) / align.eye_span(points)


def _pearson(a, b) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def lag_correlation(a, b, max_lag: int = _LAG):
    """Best Pearson r between two mouth curves and the lag of `a` behind `b`, in frames."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return max((_pearson(a[max(0, k): n + min(0, k)], b[max(0, -k): n - max(0, k)]), k)
               for k in range(-max_lag, max_lag + 1))


def jitter(points) -> float:
    """High-frequency movement of the lower jaw relative to the nose tip, in pixels."""
    relative = points[:, shape.JAW] - points[:, [1]]
    return float(np.abs(relative - gaussian_filter1d(relative, 1.0, axis=0)).mean())


def _box(points, scale: float):
    cx, cy = (points[61] + points[291]) / 2
    half = max(8, int(align.eye_span(points[None])[0] * scale))
    return max(int(cx) - half, 0), max(int(cy) - half, 0), 2 * half


def sharpness(path, points, every: int = 10) -> float:
    """Fine detail around the mouth. Only useful as a ratio between videos of the same size."""
    values = []
    for i, frame in enumerate(media.read_frames(path)):
        if i % every == 0 and i < len(points):
            x, y, side = _box(points[i], 0.45)
            grey = cv2.cvtColor(frame[y:y + side, x:x + side], cv2.COLOR_BGR2GRAY)
            values.append(cv2.Laplacian(grey, cv2.CV_64F).var())
    return float(np.median(values))


def compare(output, truth, project) -> dict:
    """Numbers for a render whose voiceover and frame rate are those of the real video `truth`."""
    made, real = landmarks.track(output, project), landmarks.track(truth, project)
    report = {"frames": len(made.points), "frames_without_face": int((~made.valid).sum()),
              "jitter_px": round(jitter(made.points), 3), "jitter_px_real": round(jitter(real.points), 3),
              "sharpness_vs_real": round(sharpness(output, made.points) / sharpness(truth, real.points), 3)}
    for name, curve in (("open", mouth_open), ("wide", mouth_wide)):
        r, lag = lag_correlation(curve(made.points), curve(real.points))
        report |= {f"mouth_{name}_r": round(r, 3), f"mouth_{name}_lag": lag}
    return report


def sheet(videos, target, project, columns: int = 8) -> None:
    """Contact sheet of the mouth region: one row per video, the same moments from left to right."""
    rows = []
    for path in videos:
        points, cells = landmarks.track(path, project).points, []
        wanted = {int(i) for i in np.linspace(0.05, 0.95, columns) * (len(points) - 1)}
        for i, frame in enumerate(media.read_frames(path)):
            if i in wanted:
                x, y, side = _box(points[i], 0.75)
                cells.append(cv2.resize(frame[y:y + side, x:x + side], (_TILE, _TILE), interpolation=cv2.INTER_CUBIC))
        if len(cells) < columns:
            raise ValueError(f"{path} is too short for a sheet of {columns} frames")
        rows.append(np.hstack(cells))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), np.vstack(rows)):
        raise ValueError(f"could not write {target}")
