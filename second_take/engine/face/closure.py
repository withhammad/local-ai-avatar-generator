# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Natural mouth sizes: let lips shut fully, and keep big openings within this person's ordinary speech.

Closing: a regression averages over what it is unsure of, so p, b and m come out slightly open. Measured on held-out
clips of one person: frames with shut lips found 50% -> 71%, with 98% of the shut frames still right.
Calming: footage can hold theatrical openings, up to 3 times the median, and the network copies them."""
import numpy as np

from . import shape

_GAIN, _SHIFT = 1.15, 2.0      # opening -> GAIN * (opening - SHIFT), crop pixels, levelling off softly at zero


def curve(gap):
    return np.logaddexp(0, _GAIN * (gap - _SHIFT))


def calm(size, knee: float, top: float):
    """Unchanged up to `knee`, then bending smoothly towards `top`."""
    return np.where(size > knee, knee + (top - knee) * np.tanh((size - knee) / (top - knee)), size)


def apply(codes, points, model: shape.ShapeModel, mouth: float | None = 1.0) -> np.ndarray:
    """Codes with natural mouth sizes. `mouth` scales the calming limits; None leaves big mouths as predicted."""
    lower = model.decode(codes, points)
    gap, wide = shape.opening(lower), shape.width(lower)
    new_gap, new_wide = curve(gap), wide
    if mouth is not None:
        new_gap = calm(new_gap, *(mouth * model.open_limit))
        base = model.wide_limit[0]
        new_wide = calm(wide, *(base + (model.wide_limit - base) * mouth))
    readout = shape.readout(model)
    change = np.stack([new_gap - gap, new_wide - wide], 1)
    return (codes + change @ (readout @ np.linalg.inv(readout.T @ readout)).T).astype(np.float32)
