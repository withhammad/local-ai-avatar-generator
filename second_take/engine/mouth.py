"""The person's real video, made to say the new voice. Only the mouth, the moustache and the chin are new:

- the cheeks and the beard are the real ones, moved gently along with the new jaw;
- the colour of the new part follows the real skin in every picture;
- the head moves less when asked (calm), while the room behind stands still."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import cutout
from .face import align, closure, faces, landmarks, media, settings, shape
from .face import render as draw

GAIN, TOP = 1.15, 1.10   # lips open a little clearer than predicted, and never wider than this person's own range (times TOP)
CALM = 0.55              # share of the real head movement that is kept when calm
_BATCH = 8
_I = {x: i for i, x in enumerate(shape.LOWER)}
_JAW = [_I[x] for x in shape.JAW]
_SIDE = _JAW + [_I[205], _I[425]]
_COARSE = np.stack(np.meshgrid(np.linspace(0, 255, 64), np.linspace(0, 255, 64)), -1).reshape(-1, 2)
_YY, _XX = np.mgrid[0:256, 0:256].astype(np.float32)
_soft = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


@dataclass
class Plan:
    """Where everything goes in every picture, in crop pixels."""
    matrix: np.ndarray       # picture -> crop
    lower: np.ndarray        # new mouth and jaw
    posed: np.ndarray        # average mouth and jaw for this head position
    was: np.ndarray          # the real mouth and jaw
    still: np.ndarray        # eyes, nose and forehead, which the mouth does not move
    near: np.ndarray         # mouth codes around each picture, for the renderer
    wide: np.ndarray         # how far out the new part reaches
    asked: np.ndarray        # opening that was asked for


def clear(codes, points, model) -> np.ndarray:
    """Lips that shut fully and open clearly, within this person's own range."""
    lower = model.decode(codes, points)
    gap, wide = shape.opening(lower), shape.width(lower)
    new_gap = closure.calm(closure.curve(gap) * GAIN, *(TOP * model.open_limit))
    new_wide = closure.calm(wide, *(model.wide_limit * np.array([1, 1.03])))
    readout = shape.readout(model)
    return (codes + np.stack([new_gap - gap, new_wide - wide], 1) @ (readout @ np.linalg.inv(readout.T @ readout)).T).astype(np.float32)


def said_by(voice, sayer, points, model, device) -> np.ndarray:
    """Mouth shapes for the voice, learned from other videos of the same person (`sayer`), in the words of this look's own shape model."""
    other = shape.ShapeModel.load(sayer.shape_file)
    codes = draw.predict_codes(voice, sayer, other, device)
    points = points[np.minimum(np.arange(len(codes)), len(points) - 1)]
    there, here = align.matrices(points, other.reference), align.matrices(points, model.reference)
    lower, full = other.decode(codes, align.apply(there, points)), align.apply(here, points).copy()
    for i in range(len(codes)):
        back = cv2.invertAffineTransform(there[i])
        full[i][shape.LOWER] = (lower[i] @ back[:, :2].T + back[:, 2]) @ here[i][:, :2].T + here[i][:, 2]
    return model.encode(full.astype(np.float32)).astype(np.float32)


def _plan(codes, points, model) -> Plan:
    matrix = align.matrices(points, model.reference)
    crop = align.apply(matrix, points)
    codes = clear(codes, crop, model)
    lower, posed = model.decode(codes, crop), model.posed(crop)
    near = np.stack([faces.window(codes, i) for i in range(len(codes))])
    was = model.decode(model.encode(crop.astype(np.float32)), crop)
    real = np.linalg.norm(crop[:, 291] - crop[:, 61], axis=1) / np.linalg.norm(posed[:, _I[291]] - posed[:, _I[61]], axis=1)
    wide = gaussian_filter1d(np.maximum(1, real / np.median(real) * 1.12 - 0.12), 2, mode="nearest")      # a real smile: reach further out
    return Plan(matrix, lower, posed, was, crop[:, shape.UPPER], near, wide, shape.opening(lower))


def _pull(plan: Plan, i: int) -> np.ndarray:
    """How far each place of the crop has to move so the real jaw follows the new one: (64, 64, 2)."""
    to = plan.lower[i][_SIDE]
    move, nose, jaw = to - plan.was[i][_SIDE], plan.posed[i][_I[2]], plan.lower[i][_JAW]
    out = jaw - nose
    fixed = np.r_[plan.still[i], jaw + out / np.linalg.norm(out, axis=1, keepdims=True) * 34]
    weight = lambda c: np.exp(-((_COARSE[:, None] - c[None]) ** 2).sum(-1) / (2 * 15.0 ** 2))
    w = weight(to)
    return ((w @ move) / (w.sum(1) + weight(fixed).sum(1) + 0.1)[:, None]).reshape(64, 64, 2).astype(np.float32)


def _with_jaw(frame, plan: Plan, i: int) -> np.ndarray:
    """The real cheeks and beard, moved along with the new jaw."""
    field, m = _pull(plan, i), plan.matrix[i]
    inverse = cv2.invertAffineTransform(m)
    corners = np.array([[0, 0], [255, 0], [0, 255], [255, 255]]) @ inverse[:, :2].T + inverse[:, 2]
    x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(corners.max(0)).astype(int) + 1, (frame.shape[1], frame.shape[0]))
    x, y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    u, v = (m[0, 0] * x + m[0, 1] * y + m[0, 2]).astype(np.float32), (m[1, 0] * x + m[1, 1] * y + m[1, 2]).astype(np.float32)
    shift = cv2.remap(field, u * 63 / 255, v * 63 / 255, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0))
    shift = shift @ inverse[:, :2].T.astype(np.float32)
    out = frame.copy()
    out[y0:y1, x0:x1] = cv2.remap(frame, x - shift[..., 0], y - shift[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return out


def _centre(plan: Plan, i: int) -> np.ndarray:
    """1 over mouth, moustache and chin, fading to 0 over the cheeks."""
    left, right = plan.posed[i][_I[61]], plan.posed[i][_I[291]]
    length = np.linalg.norm(right - left)
    along, middle = (right - left) / length, (left + right) / 2
    away = np.abs((_XX - middle[0]) * along[0] + (_YY - middle[1]) * along[1]) / (length / 2 * plan.wide[i])
    return 1 - _soft((away - 1.45) / 0.7)


def _matched(new, real, hole, centre) -> np.ndarray:
    """The new part in the colours of the real skin, compared where both are visible."""
    inside = (hole > 0).astype(np.uint8)
    ring = inside - cv2.erode(inside, np.ones((3, 3), np.uint8), iterations=12)
    ring[150:] = 0
    weight = np.maximum(ring, 4 * centre * (1 - centre) * inside)[..., None].astype(np.float32)
    apart = real.astype(np.float32) - new
    weight = weight * (np.abs(apart).max(2, keepdims=True) < 45)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 20)
    seen = blur(weight[..., 0])[..., None]
    here, sure = blur(apart * weight) / (seen + 1e-3), np.clip(seen / 0.06, 0, 1)
    return np.clip(new + here * sure + (apart * weight).sum((0, 1)) / max(weight.sum(), 1) * (1 - sure), 0, 255)


class Calmer:
    """Less head movement. With cut-outs the person alone is moved and put back over a still room."""

    def __init__(self, points, share: float, width: int, height: int, room=None):
        eyes = points[:, 263] - points[:, 33]
        seen = np.c_[points[:, [33, 133, 362, 263, 168, 6]].mean(1), np.arctan2(eyes[:, 1], eyes[:, 0]), np.log(np.linalg.norm(eyes, axis=1))]
        self.real = gaussian_filter1d(seen, 1.2, axis=0, mode="nearest")
        middle = np.median(self.real, 0)
        self.wanted = middle + (self.real - middle) * share
        self.span, self.share, self.room = float(np.exp(middle[3])), share, room
        self._x, self._y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))

    def __call__(self, frame, i: int, cut=None) -> np.ndarray:
        if self.share == 1:
            return frame
        (x, y, turn, size), (to_x, to_y, to_turn, to_size) = self.real[i], self.wanted[i]
        dx, dy = self._x - to_x, self._y - to_y
        far = np.sqrt((dx / (1.12 * self.span)) ** 2 + (dy / (1.5 * self.span)) ** 2)
        weight = (1 - _soft((far - 1) / 0.8)).astype(np.float32)           # the whole head, fading out at the collar
        scale, c, s = np.exp(size - to_size), np.cos(turn - to_turn), np.sin(turn - to_turn)
        from_x, from_y = x + scale * (c * dx - s * dy), y + scale * (s * dx + c * dy)
        map_x, map_y = (self._x + weight * (from_x - self._x)).astype(np.float32), (self._y + weight * (from_y - self._y)).astype(np.float32)
        move = lambda f, how: cv2.remap(f, map_x, map_y, how, borderMode=cv2.BORDER_REPLICATE)
        if cut is None or self.room is None:
            return move(frame, cv2.INTER_LANCZOS4)
        cut = cut.astype(np.float32) / 255
        alone = frame.astype(np.float32) - (1 - cut[..., None]) * self.room
        return np.clip(move(alone, cv2.INTER_LANCZOS4) + (1 - move(cut, cv2.INTER_LINEAR)[..., None]) * self.room, 0, 255).round().astype(np.uint8)


def room_behind(video, cuts, count: int) -> np.ndarray:
    """The room without the person: for every place the usual colour while it was visible."""
    info = media.probe(video)
    most = min(120, int(1e9 / (info.width * info.height * 3)))      # at most about 1 GB of pictures
    step = max(1, -(-count // most))
    pictures, free = [], []
    for i, (frame, cut) in enumerate(zip(media.read_frames(video), cutout.read(cuts, info.width, info.height))):
        if i % step == 0:
            pictures.append(frame)
            free.append(cv2.dilate(cut, np.ones((9, 9), np.uint8)) < 8)
    pictures, free = np.stack(pictures), np.stack(free)
    room, seen = np.zeros(pictures.shape[1:], np.float32), np.zeros(pictures.shape[1:3], int)
    for y in range(0, info.height, 64):
        part, visible = pictures[:, y:y + 64].copy(), free[:, y:y + 64]
        part[~visible] = 255                             # sorted to the end, so the middle of the visible ones is easy to find
        seen[y:y + 64] = visible.sum(0)
        middle = np.maximum(seen[y:y + 64] - 1, 0) // 2
        room[y:y + 64] = np.take_along_axis(np.sort(part, 0), middle[None, ..., None], 0)[0]
    good = cv2.erode((seen >= 3).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    across, above = np.arange(info.width), None
    for y in range(info.height):                         # places the person always covers: go on sideways from the nearest visible place
        known = across[good[y]]
        if len(known) == 0:
            room[y] = room[y] if above is None else above
            continue
        right = np.clip(np.searchsorted(known, across), 0, len(known) - 1)
        left = np.clip(right - 1, 0, len(known) - 1)
        nearest = np.where(np.abs(across - known[left]) <= np.abs(known[right] - across), known[left], known[right])
        room[y, ~good[y]] = room[y, nearest[~good[y]]]
        above = room[y]
    return room


def speak(project, video, voice, target, device, *, calm: float = CALM, cuts: Path | None = None, delay: int = 0, renderer: Path | None = None, sayer=None,
          limit: int | None = None, tick=lambda share: None) -> np.ndarray:
    """Write `target`: `video` saying `voice`. `sayer`: another look of the same person that knows the mouth movement better. Returns the mouth opening that was asked for, one value per picture."""
    model, info = shape.ShapeModel.load(project.shape_file), media.probe(video)
    net = draw.load_renderer(renderer or project.renderer_file, model, device)
    track = landmarks.track(video, project)
    codes = said_by(voice, sayer, track.points, model, device) if sayer and sayer.root != project.root else draw.predict_codes(voice, project, model, device)
    codes = codes[np.clip(np.arange(len(codes)) - delay, 0, len(codes) - 1)]
    count = min(len(codes), len(track.points), limit or len(codes))
    tick(0.12)
    points, codes = track.points[:count], codes[:count]
    plan = _plan(codes, points, model)
    whole = align.matrices(track.points, model.reference)
    references = draw.pick_references(video, whole, align.apply(whole, track.points)[:, shape.LOWER], track.valid)
    room = room_behind(video, cuts, count) if cuts and calm != 1 else None
    calmer = Calmer(points, calm, info.width, info.height, room)
    tick(0.18)
    pictures = media.read_frames(video, 0, count)
    masks = cutout.read(cuts, info.width, info.height) if room is not None else iter(lambda: None, 0)
    with media.VideoWriter(target, info.width, info.height, settings.FPS, voice, crf=8) as writer:
        for start in range(0, count, _BATCH):
            index = range(start, min(count, start + _BATCH))
            real = [_with_jaw(next(pictures), plan, i) for i in index]
            cut = [next(masks) for _ in index]
            crops = [align.crop(f, plan.matrix[i]) for f, i in zip(real, index)]
            stacks = [faces.assemble(c, plan.lower[i], plan.posed[i], model.drop, references) for c, i in zip(crops, index)]
            for i, frame, crop, stack, new, mask in zip(index, real, crops, stacks, draw.repaint(net, stacks, plan.near[list(index)], device), cut):
                centre = _centre(plan, i)
                new = _matched(new.astype(np.float32), crop, stack[3], centre)
                out = draw.paste(frame, new, (draw.fade(stack[3]) * centre).astype(np.float32), plan.matrix[i])
                writer.write(calmer(out, i, None if mask is None else _with_jaw(mask, plan, i)))
            tick(0.18 + 0.82 * (index[-1] + 1) / count)
    return plan.asked
