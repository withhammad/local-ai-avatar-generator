# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Head-stabilised crop: a similarity transform fixed on eyes and nose bridge, never on the mouth or chin."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import settings

ANCHORS = [33, 133, 362, 263, 168, 6, 197, 195, 5]
_RIGHT_EYE, _LEFT_EYE, _CHIN = 33, 263, 152
_SIGMA = 1.0
_ROUNDS = 4


def _complex(points):
    return points[..., 0].astype(np.float64) + 1j * points[..., 1].astype(np.float64)


def fit(points, reference):
    """Per-frame similarity (gain, shift) as complex numbers: canonical = gain * point + shift."""
    a, b = _complex(points[:, ANCHORS]), _complex(reference)
    ac, bc = a.mean(1, keepdims=True), b.mean()
    gain = (np.conj(a - ac) * (b - bc)).sum(1) / (np.abs(a - ac) ** 2).sum(1)
    return gain, bc - gain * ac[:, 0]


def eye_span(points) -> np.ndarray:
    """Distance between the outer eye corners, frame by frame."""
    return np.linalg.norm(points[:, _RIGHT_EYE] - points[:, _LEFT_EYE], axis=1)


def mean_reference(points) -> np.ndarray:
    """Average anchor layout in crop pixels, centred on the origin, eyes settings.EYE_SPAN apart."""
    def normalise(layout):
        layout = layout - layout.mean(0)
        span = np.linalg.norm(layout[ANCHORS.index(_RIGHT_EYE)] - layout[ANCHORS.index(_LEFT_EYE)])
        return layout * settings.EYE_SPAN / span

    span = eye_span(points)
    reference = normalise(points[np.argsort(span)[len(span) // 2], ANCHORS].astype(np.float64))
    for _ in range(_ROUNDS):
        gain, shift = fit(points, reference)
        mean = (gain[:, None] * _complex(points[:, ANCHORS]) + shift[:, None]).mean(0)
        reference = normalise(np.stack([mean.real, mean.imag], 1))
    return reference


def fit_reference(tracks) -> np.ndarray:
    """Reference for this person, made smaller when a long face would leave the crop at the bottom."""
    reference = mean_reference(np.concatenate([t[::10] for t in tracks]))
    chins = np.concatenate([apply(matrices(t, reference), t)[:, _CHIN, 1] for t in tracks])
    low = np.percentile(chins, 99)
    if low <= settings.CHIN_LIMIT:
        return reference
    return reference * (settings.CHIN_LIMIT - settings.ANCHOR_Y) / (low - settings.ANCHOR_Y)


def matrices(points, reference, sigma: float = _SIGMA) -> np.ndarray:
    """(n, 2, 3) affine matrices, frame pixels -> crop pixels, smoothed over time."""
    gain, _ = fit(points, reference)
    centre = _complex(points[:, ANCHORS]).mean(1)
    if sigma:
        smooth = lambda x: gaussian_filter1d(x, sigma, mode="nearest")
        gain = smooth(gain.real) + 1j * smooth(gain.imag)
        centre = smooth(centre.real) + 1j * smooth(centre.imag)
    shift = (settings.SIZE / 2 - 0.5) + 1j * (settings.ANCHOR_Y - 0.5) - gain * centre
    rows = [[gain.real, -gain.imag, shift.real], [gain.imag, gain.real, shift.imag]]
    return np.array(rows).transpose(2, 0, 1)


def apply(matrix, points) -> np.ndarray:
    """Transform (n, k, 2) points with (n, 2, 3) matrices."""
    return np.einsum("nij,nkj->nki", matrix[:, :, :2], points) + matrix[:, None, :, 2]


def crop(frame, matrix) -> np.ndarray:
    size = (settings.SIZE, settings.SIZE)
    return cv2.warpAffine(frame, matrix, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
