# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Pose-free lower-face shape: what head pose predicts is removed, the rest is a few PCA coefficients."""
import hashlib
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import settings

# Landmarks the mouth does not move. They stand in for head pose.
UPPER = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 127, 356, 10, 9, 151]
OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
EXTRA = [2, 98, 327, 164, 18, 200, 199, 175, 205, 425, 57, 287, 212, 432]
LOWER = OUTER_LIP + INNER_LIP + JAW + EXTRA
_LIP_WEIGHT = 2.0        # lips count more than jaw and cheeks in the PCA
_N_OUT, _N_IN, _N_JAW = len(OUTER_LIP), len(INNER_LIP), len(JAW)
_SHIFT = 4               # sub-pixel bits for cv2 polygon drawing


@dataclass(frozen=True)
class ShapeModel:
    reference: np.ndarray    # (anchors, 2) canonical anchor layout
    pose: np.ndarray         # (len(UPPER)*2+1, len(LOWER)*2) linear map
    mean: np.ndarray         # (len(LOWER)*2,)
    basis: np.ndarray        # (components, len(LOWER)*2), orthonormal in weighted space
    scale: np.ndarray        # (components,) standard deviations
    drop: float              # lowest the chin goes below its pose-predicted place, crop pixels
    open_limit: np.ndarray   # mouth opening: untouched below the first value, never above the second, crop pixels
    wide_limit: np.ndarray   # the same for mouth width

    def save(self, path):
        np.savez(path, **asdict(self))

    @staticmethod
    def load(path) -> "ShapeModel":
        if not path.exists():
            raise ValueError(f"{path} is missing: prepare the videos first")
        with np.load(path) as data:
            return ShapeModel(**{k: data[k] if data[k].ndim else float(data[k]) for k in data.files})

    @property
    def stamp(self) -> str:
        """Identifies this model. Checkpoints carry it, so one trained for another person or face region is refused."""
        digest = hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in asdict(self).values()))
        return f"{settings.HOLE_VERSION}-{digest.hexdigest()[:12]}"

    def check(self, stamp: str, path) -> None:
        if stamp != self.stamp:
            raise ValueError(f"{path} belongs to another shape model or code version: move it away and train again")

    def posed(self, crop_points) -> np.ndarray:
        """Average lower face for this head pose, (n, lower, 2). Independent of the mouth."""
        return (_design(crop_points) @ self.pose).reshape(len(crop_points), -1, 2)

    def encode(self, crop_points) -> np.ndarray:
        residual = crop_points[:, LOWER].reshape(len(crop_points), -1) - _design(crop_points) @ self.pose
        return ((residual - self.mean) * weights() @ self.basis.T / self.scale).astype(np.float32)

    def decode(self, codes, crop_points) -> np.ndarray:
        """Codes + head pose of the given frames -> lower-face points in crop pixels."""
        residual = codes * self.scale @ self.basis / weights() + self.mean
        return self.posed(crop_points) + residual.reshape(len(codes), -1, 2)


def opening(lower) -> np.ndarray:
    """Gap between the inner lips, crop pixels."""
    return lower[:, LOWER.index(14), 1] - lower[:, LOWER.index(13), 1]


def width(lower) -> np.ndarray:
    return lower[:, LOWER.index(291), 0] - lower[:, LOWER.index(61), 0]


def readout(model: ShapeModel) -> np.ndarray:
    """How much one unit of each coefficient changes opening and width: (components, 2)."""
    linear = (model.scale[:, None] * model.basis / weights()).reshape(len(model.scale), -1, 2)
    return np.stack([opening(linear), width(linear)], 1)


def natural_limits(lower):
    """Sizes this person's mouth rarely exceeds, as (start of the soft limit, limit) for opening and width."""
    gap, wide = opening(lower), width(lower)
    middle, big = np.percentile(gap, [50, 90])
    usual, broad = np.percentile(wide, [50, 95])
    return np.array([0.86 * middle, big]), np.array([min(1.04 * usual, broad - 1), broad])


def weights() -> np.ndarray:
    lips = _N_OUT + _N_IN
    return np.repeat(np.r_[np.full(lips, _LIP_WEIGHT), np.ones(len(LOWER) - lips)], 2)


def _design(crop_points) -> np.ndarray:
    upper = (crop_points[:, UPPER].reshape(len(crop_points), -1) - settings.SIZE / 2) / settings.SIZE
    return np.concatenate([upper, np.ones((len(upper), 1))], 1)


def fit(crop_points, reference, components: int = settings.COMPONENTS, ridge: float = 1e-4) -> ShapeModel:
    design = _design(crop_points)
    lower = crop_points[:, LOWER].reshape(len(crop_points), -1)
    gram = design.T @ design + ridge * len(design) * np.eye(design.shape[1])
    pose = np.linalg.solve(gram, design.T @ lower)
    residual = lower - design @ pose
    mean = residual.mean(0)
    weighted = (residual - mean) * weights()
    values, vectors = np.linalg.eigh(weighted.T @ weighted / len(weighted))
    order = np.argsort(values)[::-1][:components]
    chin = LOWER.index(152) * 2 + 1
    drop = float(np.percentile(residual[:, chin], 99.9))
    return ShapeModel(reference, pose, mean, vectors[:, order].T, np.sqrt(values[order]), drop,
                      *natural_limits(crop_points[:, LOWER]))


def _fill(polygon) -> np.ndarray:
    canvas = np.zeros((settings.SIZE, settings.SIZE), np.uint8)
    cv2.fillPoly(canvas, [np.round(polygon * (1 << _SHIFT)).astype(np.int32)], 255, cv2.LINE_AA, _SHIFT)
    return canvas


def maps(lower) -> np.ndarray:
    """(size, size, 3) uint8: outer lips, mouth opening, face inside the jaw line."""
    jaw = lower[_N_OUT + _N_IN:][:_N_JAW]
    return np.dstack([_fill(lower[:_N_OUT]), _fill(lower[_N_OUT:_N_OUT + _N_IN]), _fill(jaw)])


def hole(posed, drop: float, margin: float = 7.0) -> np.ndarray:
    """Region to regenerate, uint8 mask. Built from head pose only, so it cannot give away the source mouth."""
    jaw = posed[_N_OUT + _N_IN:][:_N_JAW][1:-1]
    nose, right_wing, left_wing, right_cheek, left_cheek = (posed[LOWER.index(i)] for i in (2, 98, 327, 205, 425))
    away = jaw - nose
    unit = away / np.linalg.norm(away, axis=1, keepdims=True)
    depth = np.clip(unit[:, 1:], 0, 1) ** 1.5
    outline = jaw + unit * margin + np.array([0, 1]) * depth * (max(drop, 0) + margin)
    # Up beside the nose to just under the glasses: smile creases left standing there betray the source's smile.
    top = np.array([left_cheek + [14, -20], left_wing + [9, -15], left_wing + [6, 1], nose + [0, 7],
                    right_wing + [-6, 1], right_wing + [-9, -15], right_cheek + [-14, -20]])
    return _fill(np.concatenate([outline, top]))
