"""Do the lips follow the voice? Two checks:

1. Built in: the mouth in the finished picture is measured again and compared with the opening the voice asked for.
2. Optional: SyncNet, an independent judge that never saw this person (research licence, see THIRD_PARTY_NOTICES.md).
   Its network layout is adapted from github.com/joonson/syncnet_python (MIT)."""
import collections
import math
import pickle
import struct

import cv2
import numpy as np

from .. import models
from .face import evaluate, landmarks, media

_LATE = 15               # pictures searched either way


def follows(video, asked, project) -> dict:
    """{"lips": 0..1, "late": pictures, "seen": share of pictures with a face}"""
    track = landmarks.track(video, project)
    match, late = evaluate.lag_correlation(evaluate.mouth_open(track.points), np.asarray(asked, float))
    return {"lips": round(max(0.0, match), 3), "late": int(late), "seen": round(float(track.valid.mean()), 3)}


# ---- the independent judge ----

_KINDS = {"FloatStorage": np.float32, "LongStorage": np.int64, "DoubleStorage": np.float64, "IntStorage": np.int32, "HalfStorage": np.float16}


class _Kind:
    def __init__(self, kind):
        self.kind = kind


class _Numbers(pickle.Unpickler):
    """Reads an old PyTorch file as plain numbers. Nothing in the file can run: all names but these few are refused."""
    store: dict

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, stride, *_: (storage, offset, tuple(size), tuple(stride))
        if module in ("torch", "torch.cuda") and name in _KINDS:
            return _Kind(_KINDS[name])
        raise pickle.UnpicklingError(f"not allowed: {module}.{name}")

    def persistent_load(self, key):
        _, kind, name, _, count = key[:5]
        self.store[str(name)] = (kind.kind, count)
        return str(name)


def _weights(path) -> dict:
    store, raw = {}, {}
    with open(path, "rb") as handle:
        def part():
            reader = _Numbers(handle, encoding="latin1")
            reader.store = store
            return reader.load()
        if part() != 0x1950A86A20F9469CFC6C:
            raise ValueError("the SyncNet file is not the expected one")
        part(), part()
        found = part()
        for key in part():
            kind, count = store[str(key)]
            if struct.unpack("<q", handle.read(8))[0] != count:
                raise ValueError("the SyncNet file is damaged")
            raw[str(key)] = np.frombuffer(handle.read(count * np.dtype(kind).itemsize), kind)

    def real(value):
        key, offset, size, stride = value
        return np.lib.stride_tricks.as_strided(raw[key][offset:], size, [raw[key].itemsize * s for s in stride]).copy()
    return {k: real(v) for k, v in found.items() if isinstance(v, tuple)}


def _network():
    from torch import nn

    def flat(a, b, size, stride=1, pad=0):
        return [nn.Conv2d(a, b, size, stride, pad), nn.BatchNorm2d(b), nn.ReLU()]

    def deep(a, b, size, stride=1, pad=0):
        return [nn.Conv3d(a, b, size, stride, pad), nn.BatchNorm3d(b), nn.ReLU()]

    def end():
        return nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 1024))

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.netcnnaud = nn.Sequential(
                *flat(1, 64, 3, pad=1), nn.MaxPool2d(1, 1), *flat(64, 192, 3, pad=1), nn.MaxPool2d(3, (1, 2)),
                *flat(192, 384, 3, pad=1), *flat(384, 256, 3, pad=1), *flat(256, 256, 3, pad=1), nn.MaxPool2d(3, 2),
                *flat(256, 512, (5, 4)))
            self.netcnnlip = nn.Sequential(
                *deep(3, 96, (5, 7, 7), (1, 2, 2)), nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
                *deep(96, 256, (1, 5, 5), (1, 2, 2), (0, 1, 1)), nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
                *deep(256, 256, (1, 3, 3), pad=(0, 1, 1)), *deep(256, 256, (1, 3, 3), pad=(0, 1, 1)), *deep(256, 256, (1, 3, 3), pad=(0, 1, 1)),
                nn.MaxPool3d((1, 3, 3), (1, 2, 2)), *deep(256, 512, (1, 6, 6)))
            self.netfcaud, self.netfclip = end(), end()

        def sound(self, x):
            return self.netfcaud(self.netcnnaud(x).flatten(1))

        def mouth(self, x):
            return self.netfclip(self.netcnnlip(x).flatten(1))

    return Judge()


def _mfcc(x, rate=16000):
    """The sound features SyncNet was trained with: 13 mel cepstra, 100 a second."""
    from scipy.fft import dct
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    size, hop, points = 400, 160, 512
    count = 1 if len(x) <= size else 1 + math.ceil((len(x) - size) / hop)
    x = np.append(x, np.zeros((count - 1) * hop + size - len(x)))
    power = np.abs(np.fft.rfft(x[np.arange(size)[None] + np.arange(count)[:, None] * hop], points)) ** 2 / points
    small = np.finfo(float).eps
    mel = np.linspace(0, 2595 * np.log10(1 + rate / 2 / 700), 28)
    edge = np.floor((points + 1) * 700 * (10 ** (mel / 2595) - 1) / rate)
    bank = np.zeros((26, points // 2 + 1))
    for j in range(26):
        for i in range(int(edge[j]), int(edge[j + 1])):
            bank[j, i] = (i - edge[j]) / (edge[j + 1] - edge[j])
        for i in range(int(edge[j + 1]), int(edge[j + 2])):
            bank[j, i] = (edge[j + 2] - i) / (edge[j + 2] - edge[j + 1])
    out = dct(np.log(np.maximum(power @ bank.T, small)), type=2, axis=1, norm="ortho")[:, :13] * (1 + 11 * np.sin(np.pi * np.arange(13) / 22))
    out[:, 0] = np.log(np.maximum(power.sum(1), small))
    return out


def _faces(video, project, most):
    from scipy.signal import medfilt
    points = landmarks.track(video, project).points
    low, high = points.min(1), points.max(1)

    def calm(v):
        v = medfilt(v, 13)
        v[:6], v[-6:] = v[6], v[-7]
        return v
    half, (cx, cy) = calm((high - low).max(1) / 2), (calm((low + high)[:, k] / 2) for k in (0, 1))
    out, wide = [], 0.4
    for i, frame in enumerate(media.read_frames(video, 0, min(most, len(points)))):
        edge = int(half[i] * (1 + 2 * wide))
        frame = cv2.copyMakeBorder(frame, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=(110, 110, 110))
        y, x = cy[i] + edge, cx[i] + edge
        face = frame[int(y - half[i]):int(y + half[i] * (1 + 2 * wide)), int(x - half[i] * (1 + wide)):int(x + half[i] * (1 + wide))]
        out.append(cv2.resize(face, (224, 224)))
    return np.stack(out)


def judge(video, project, most: int = 750, tick=lambda share: None) -> dict | None:
    """{"confidence", "late"}, or None without the optional model. Late is counted in pictures: 0 is on time, below 0 the mouth is early."""
    if not models.BY_ID["judge"].ready():
        return None
    import torch
    from torch.nn import functional as F
    net, known = _network(), _weights(models.BY_ID["judge"].path())
    net.load_state_dict({k: torch.from_numpy(np.asarray(known[k])) if k in known else v for k, v in net.state_dict().items()})
    net.eval()
    pictures = _faces(video, project, most)
    wave = media.read_audio(video, 16000).astype(float) * 32768
    count = min(len(pictures), len(wave) // 640) - 5
    if count < 25:
        return None
    seen = torch.from_numpy(pictures).float().permute(3, 0, 1, 2)[None]
    heard = torch.from_numpy(_mfcc(wave).T.copy()).float()[None, None]
    mouths, sounds = [], []
    with torch.no_grad():
        for start in range(0, count, 20):
            part = range(start, min(count, start + 20))
            mouths.append(net.mouth(torch.cat([seen[:, :, j:j + 5] for j in part])))
            sounds.append(net.sound(torch.cat([heard[:, :, :, j * 4:j * 4 + 20] for j in part])))
            tick(part[-1] / count)
    mouths, sounds = torch.cat(mouths), F.pad(torch.cat(sounds), (0, 0, _LATE, _LATE))
    apart = torch.stack([F.pairwise_distance(mouths[[i]].repeat(2 * _LATE + 1, 1), sounds[i:i + 2 * _LATE + 1]) for i in range(count)], 1).mean(1)
    least, at = apart.min(0)
    return {"confidence": round(float(apart.median() - least), 2), "late": _LATE - int(at)}
