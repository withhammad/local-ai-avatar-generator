# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Per-frame face landmarks (MediaPipe, 478 points), kept on disk so each video is tracked once."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import media, models

_POINTS = 478


@dataclass(frozen=True)
class Track:
    points: np.ndarray   # (frames, 478, 2) pixels in the full frame
    valid: np.ndarray    # (frames,) bool


def _cache_path(path: Path, project) -> Path:
    stat = path.stat()
    key = hashlib.sha256(f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    return project.cache_dir / "landmarks" / f"{path.stem[:60]}-{key}.npz"


def detector(project=None, faces: int = 1):
    """Function (frame, window) -> (478, 2) points in frame pixels, or None. detect.count = faces seen last."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    model = models.require(None, "face_landmarker.task")
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)), num_faces=faces)
    landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(frame, window=None):
        x0, y0, x1, y1 = window or (0, 0, frame.shape[1], frame.shape[0])
        rgb = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        found = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy())).face_landmarks
        detect.count = len(found)
        if not found:
            return None
        return np.array([(p.x * (x1 - x0) + x0, p.y * (y1 - y0) + y0) for p in found[0]], np.float32)

    detect.count = 0
    return detect


def _window(points, width, height):
    """Square region 2.6 face heights wide around the face, clipped to the frame."""
    lo, hi = points.min(0), points.max(0)
    half = 1.3 * (hi - lo).max()
    cx, cy = (lo + hi) / 2
    return (max(0, int(cx - half)), max(0, int(cy - half)),
            min(width, int(cx + half)), min(height, int(cy + half)))


def track(path, project) -> Track:
    path = Path(path)
    cached = _cache_path(path, project)
    if cached.exists():
        with np.load(cached) as data:
            return Track(data["points"], data["valid"])
    info, detect = media.probe(path), detector(project)
    window, points, valid = None, [], []
    for frame in media.read_frames(path):
        found = detect(frame, window)
        if found is None and window is not None:
            found = detect(frame)
        valid.append(found is not None)
        points.append(np.full((_POINTS, 2), np.nan, np.float32) if found is None else found)
        window = window if found is None else _window(found, info.width, info.height)
    if not any(valid):
        raise ValueError(f"no face found in {path}")
    result = Track(_fill(np.stack(points), np.array(valid)), np.array(valid))
    cached.parent.mkdir(parents=True, exist_ok=True)
    part = cached.with_name(cached.stem + ".part.npz")
    np.savez_compressed(part, points=result.points, valid=result.valid)
    os.replace(part, cached)
    return result


def _fill(points, valid):
    """Linear interpolation over frames without a detection."""
    index = np.arange(len(points))
    flat = points.reshape(len(points), -1)
    filled = np.stack([np.interp(index, index[valid], column[valid]) for column in flat.T], 1)
    return filled.reshape(points.shape).astype(np.float32)
