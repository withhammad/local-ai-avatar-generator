"""Chooses real movement for a new script: long, uninterrupted stretches of the person's own videos that fit the rhythm of the voice,
joined where the body is in nearly the same place, in pauses and where a sentence begins. No stretch is shown twice when there is
enough video, stretches of the last videos are avoided, and the video ends with quiet hands. Around each join a few pictures are
melted together."""
import json
import random

import cv2
import numpy as np

from .face import landmarks, media, settings
from .face.project import read_json

_MOST = 12000            # pictures to choose from; more would only cost memory
_EDGE = 6                # pictures at the ends of a clip that are not used
_VOICE = 2.0             # price of movement that does not fit the loudness of the voice
_JOIN, _BASE, _TALK = 0.22, 5.0, 8.0      # price of a visible difference, of any change, and of a change while speaking
_MIDDLE, _SEEN, _REST = 6.0, 0.25, 0.10   # price of a change inside a sentence, of a picture from the last videos, and of busy hands at the end
_AGAIN, _LATER, _FAR = 5.0, 1.5, 1500     # price of a picture that was shown already, the same after a long time, and that time in pictures


def _level(loud) -> np.ndarray:
    """Loudness as 0 (pause) to 1 (loud), the same for a quiet and a loud recording."""
    from scipy.ndimage import gaussian_filter1d
    loud = np.log(loud + 1e-4)
    low, high = np.percentile(loud, [8, 92])
    return gaussian_filter1d(np.clip((loud - low) / max(high - low, 1e-3), 0, 1), 1.2)


def _loudness(path, count: int | None = None) -> np.ndarray:
    wave, hop = media.read_audio(path, 16000), 16000 // settings.FPS
    count = count or int(np.ceil(len(wave) / hop))
    wave = np.pad(wave, (0, max(0, count * hop - len(wave))))[: count * hop]
    return np.sqrt((wave.reshape(count, hop) ** 2).mean(1) + 1e-9)


def _recordings(project) -> dict[str, list[str]]:
    """The pieces of every recording that follow each other without a gap, so movement can run on across the cuts."""
    there, out = {p.stem for p in project.clips()}, {}
    for entry in read_json(project.manifest_file, {}).values():
        now = []
        for piece in [p["clip"] for p in entry["pieces"]] + [None]:
            if piece in there:
                now.append(piece)
            elif now:
                out[now[0]] = now
                now = []
    return out


def _pictures(project, pieces: list[str], start: int, count: int):
    """Pictures [start, start + count) of a recording, read from its pieces."""
    for stem in pieces:
        length = len(landmarks.track(project.clip(stem), project).points)
        if start < length and count > 0:
            take = min(count, length - start)
            yield from media.read_frames(project.clip(stem), start, take)
            count -= take
            start = 0
        else:
            start -= length


def _study(path, project) -> dict:
    """What the body and the head do in every picture of one piece. Kept, so each piece is studied once."""
    kept = project.root / "study" / f"{path.stem}.npz"
    if kept.exists():
        with np.load(kept) as data:
            return dict(data)
    track, info = landmarks.track(path, project), media.probe(path)
    points, unit = track.points, 720 / min(info.width, info.height)
    left, right = points[:, 33], points[:, 263]
    middle, eyes = (left + right) / 2, right - left
    span = np.linalg.norm(eyes, axis=1)
    size = (36, round(36 * info.height / info.width))
    small = np.stack([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in media.read_frames(path)])
    count = min(len(small), len(points))
    gap = lambda a, b: np.linalg.norm(points[:, a] - points[:, b], axis=1) / span
    pose = np.c_[middle * unit * 0.9, span * unit * 0.9, np.degrees(np.arctan2(eyes[:, 1], eyes[:, 0])) * 1.3,
                 (points[:, 1, 0] - middle[:, 0]) / span * 78, (points[:, 1, 1] - middle[:, 1]) / span * 78,
                 (gap(159, 145) + gap(386, 374)) * 40, (gap(105, 159) + gap(334, 386)) * 30][:count]
    found = {"small": small[:count], "pose": pose.astype(np.float32), "loud": _loudness(path, count), "valid": track.valid[:count],
             "collar": (np.median(points[:, 152, 1]) + 0.35 * np.median(span)) / info.height, "size": np.array([info.width, info.height])}
    kept.parent.mkdir(exist_ok=True)
    part = kept.with_suffix(".part.npz")
    np.savez_compressed(part, **found)
    part.replace(kept)
    return found


def _look_of(studies: list[dict]) -> tuple[np.ndarray, int]:
    """One row per picture that says where the body, the head and the eyes are, and how many numbers of it are the body."""
    below = min(0.8, float(np.median([s["collar"] for s in studies])))                            # the body: everything below the collar
    body = np.concatenate([s["small"][:, round(below * s["small"].shape[1]):] for s in studies])
    body = np.stack([cv2.GaussianBlur(b, (0, 0), 0.8).reshape(-1) for b in body]).astype(np.float32)
    return np.c_[body / np.sqrt(body.shape[1]) * 2.2, np.concatenate([s["pose"] for s in studies])].astype(np.float32), body.shape[1]


def _whole(project, pieces: list[str]) -> dict:
    """The study of a whole recording."""
    parts = [_study(project.clip(p), project) for p in pieces]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("small", "pose", "loud", "valid")} | {k: parts[0][k] for k in ("size", "collar")}


def choose(project, voice, seed: str, calm: bool, starts=(), before=(), tick=lambda share: None) -> list[dict]:
    """[{"pieces", "start", "count"}]: real stretches that together are exactly as long as the voice.
    `starts`: seconds where a sentence begins. `before`: what was chosen for the last videos, so this one looks different."""
    import torch
    groups, studies = _recordings(project), {}
    for i, (name, pieces) in enumerate(groups.items()):
        studies[name] = _whole(project, pieces)
        tick(0.5 * (i + 1) / len(groups))
    sizes = {}
    for name, s in studies.items():
        sizes.setdefault(tuple(s["size"]), []).append(name)
    names = max(sizes.values(), key=lambda group: sum(len(studies[x]["loud"]) for x in group))     # one size of picture per video
    random.Random(seed).shuffle(names)                                                            # another video, other movements
    used, total = [], 0
    for name in names:
        if total and total + len(studies[name]["loud"]) > _MOST:
            continue
        used.append(name)
        total += len(studies[name]["loud"])
    wanted = _level(_loudness(voice))
    length = len(wanted)

    together = lambda each: np.concatenate([each(studies[s]) for s in used])[:_MOST]
    features, body = _look_of([studies[s] for s in used])
    features = features[:_MOST]
    level, valid = together(lambda s: _level(s["loud"])), together(lambda s: s["valid"])
    clip = np.concatenate([np.full(len(studies[s]["loud"]), i) for i, s in enumerate(used)])[:_MOST]
    place = together(lambda s: np.arange(len(s["loud"])))
    n = len(level)
    ends = np.r_[clip[1:] != clip[:-1], True]
    edge = np.zeros(n, bool)
    for i in range(len(used)):
        index = np.flatnonzero(clip == i)
        edge[index[:_EDGE]] = edge[index[-_EDGE:]] = True

    # how different two pictures are, looking at a few around them so the direction of a movement counts as well.
    # every second picture is enough to leave from and to arrive at, and four times quicker
    x, half = torch.tensor(features), torch.arange(0, n, 2)
    price = torch.zeros(len(half), len(half))
    for k in (-3, 0, 3):
        y = x[torch.clamp(half + k, 0, n - 1)]
        q = (y * y).sum(1)
        price += q[:, None] + q[None] - 2 * y @ y.T
    price = torch.sqrt(torch.clamp(price / 3, min=0))
    price = price * _JOIN + 0.03 * torch.clamp(price - 14, min=0) ** 2
    never = torch.tensor(edge)[half]
    price[never] = price[:, never] = 1e5
    same, where = torch.tensor(clip)[half], torch.tensor(place)[half]
    for i in range(0, len(half), 512):
        price[i:i + 512][(same[i:i + 512, None] == same[None]) & ((where[i:i + 512, None] - where[None]).abs() < 25)] = 1e5
    moving = np.r_[np.linalg.norm(np.diff(features, axis=0), axis=1), 0]
    moving[ends] = 0
    seen = np.zeros(n, bool)
    for run in before:
        for i, name in enumerate(used):
            if groups[name] == run["pieces"]:
                seen |= (clip == i) & (place >= run["start"]) & (place < run["start"] + run["count"])
    own = (0.02 * np.minimum(moving, 12) if calm else 0) + np.where(valid, 0, 30) + np.where(edge, 3, 0) + np.where(seen, _SEEN, 0)
    rest = features[:, :body] - np.median(features[:, :body], 0)              # hands where they usually rest, and still
    quiet = torch.tensor(_REST * np.linalg.norm(rest, axis=1) + 2 * np.minimum(moving, 12), dtype=torch.float32)
    begins = {round(s * settings.FPS) + k for s in starts for k in range(-5, 6)}

    def solve(taken):
        def cost(t):
            again = np.zeros(n, np.float32)
            for low, high, a, b in taken:                     # these pictures belong to another moment of this video
                if not a <= t < b:
                    dear = _AGAIN if min(abs(t - a), abs(t - b)) < _FAR else _LATER
                    again[low:high] = np.maximum(again[low:high], dear)
            return torch.tensor((_VOICE * np.abs(level - wanted[t]) + own + again).astype(np.float32))
        total, back = cost(0) + torch.tensor(np.where(edge, 1e3, 0).astype(np.float32)), np.zeros((length, n), np.int32)
        first = torch.tensor(np.r_[True, ends[:-1]])
        for t in range(1, length):
            stay = torch.full((n,), 1e9)
            stay[1:] = total[:-1]
            stay[first] = 1e9
            came = np.arange(n) - 1
            pause = float(wanted[max(0, t - 2): t + 3].min())
            good = pause < 0.35 or t in begins                # a change is cheapest in a pause or with a new sentence, but never impossible
            if (good or t % 4 == 0) and t < length - 30:      # the last second runs on without a change
                value, source = (total[half][:, None] + price).min(0)
                value = value + _BASE + _TALK * pause + (0 if good else _MIDDLE)
                take = value < stay[half]
                stay[half] = torch.where(take, value, stay[half])
                came[::2] = np.where(take.numpy(), source.numpy() * 2, came[::2])
            total = stay + cost(t)
            back[t] = came
        at = int((total + quiet).argmin())
        path = [at]
        for t in range(length - 1, 0, -1):
            at = int(back[t, at])
            path.append(at)
        return np.array(path[::-1])

    taken, best, rounds = [], None, 10 if length < 2000 else 5
    for r in range(rounds):
        path = solve(taken)
        tick(0.5 + 0.45 * (r + 1) / rounds)
        cuts = [0] + [t for t in range(1, length) if path[t] != path[t - 1] + 1 or ends[path[t - 1]]] + [length]
        runs = sorted(((a, b, int(path[a])) for a, b in zip(cuts, cuts[1:])), key=lambda run: run[0] - run[1])       # the longest first
        twice = length - len(np.unique(path))
        if best is None or twice < best[0]:
            best = (twice, path, cuts)
        if not twice:
            break
        shown = np.zeros(n, bool)
        for a, b, low in runs:                                # a stretch that is shown again belongs to its longest showing
            high = low + b - a
            if any(low < o + d - c and o < high for c, d, o in runs if (c, d) != (a, b)) and not shown[low:high].any():
                taken.append((max(0, low - 12), high + 12, a, b))
            shown[low:high] = True
    _, path, cuts = best
    return [{"pieces": groups[used[clip[path[a]]]], "start": int(place[path[a]]), "count": b - a} for a, b in zip(cuts, cuts[1:])]


def _melt(a, b, share: float, flow) -> np.ndarray:
    """A picture between two pictures: both are moved towards each other and mixed."""
    grey = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in (a, b)]
    h, w = a.shape[:2]
    there, back = (cv2.resize(flow.calc(p, q, None), (w, h)) * 2 for p, q in (grey, grey[::-1]))
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    move = lambda f, m, s, how: cv2.remap(f, x + s * m[..., 0], y + s * m[..., 1], how, borderMode=cv2.BORDER_REPLICATE)
    first, second = move(there, there, -share, cv2.INTER_LINEAR), move(back, back, -(1 - share), cv2.INTER_LINEAR)
    early, late = move(a, first, -share, cv2.INTER_LANCZOS4), move(b, second, -(1 - share), cv2.INTER_LANCZOS4)
    apart = np.maximum(*(cv2.GaussianBlur(np.linalg.norm(e, axis=2), (0, 0), 4) for e in
                         (first + move(back, first, 1 - share, cv2.INTER_LINEAR), second + move(there, second, share, cv2.INTER_LINEAR))))
    quick = np.clip((share - 0.5) * 4 + 0.5, 0, 1)            # where the two do not agree: a quick change instead of a double picture
    mix = np.clip(share + (quick - share) * np.clip((apart - 3) / 8, 0, 1), 0, 1)[..., None].astype(np.float32)
    return np.clip(early * (1 - mix) + late * mix, 0, 255).round().astype(np.uint8)


def _upright(project, runs, info) -> tuple[int, int]:
    """(left edge, width) of an upright 9:16 part of a wide picture, with the face in the middle."""
    width = min(info.width, round(info.height * 9 / 16 / 2) * 2)
    middle = [landmarks.track(project.clip(p), project).points[:, [33, 263], 0].mean(1) for r in runs for p in r["pieces"]]
    return int(np.clip(np.median(np.concatenate(middle)) - width / 2, 0, info.width - width)) // 2 * 2, width


def join(project, runs: list[dict], target, upright: bool = False, tick=lambda share: None) -> None:
    """The chosen stretches as one video without sound. `upright`: only the 9:16 part around the face."""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    info, done, total = media.probe(project.clip(runs[0]["pieces"][0])), 0, sum(r["count"] for r in runs)
    left, width = _upright(project, runs, info) if upright else (0, info.width)
    half = [min(_EDGE - 1, max(1, a["count"] // 2), max(1, b["count"] // 2)) for a, b in zip(runs, runs[1:])]
    tail = []                                                 # the stretch before, continued into this one
    with media.VideoWriter(target, width, info.height, settings.FPS, crf=10) as writer:
        for i, run in enumerate(runs):
            before, after = half[i - 1] if i else 0, half[i] if i < len(half) else 0
            source = _pictures(project, run["pieces"], run["start"] - before, run["count"] + before + after)
            keep = []
            for k, frame in enumerate(source):
                frame = np.ascontiguousarray(frame[:, left:left + width])
                place = k - before                            # 0 is the first picture of this stretch
                if i and k < 2 * before:                      # both stretches exist here: melt them
                    share = (k + 1) / (2 * before + 1)
                    frame_out = _melt(tail[k], frame, share * share * (3 - 2 * share), flow)
                else:
                    frame_out = frame
                if place >= run["count"] - after:
                    keep.append(frame.copy())                 # shown melted with the next stretch
                    continue
                writer.write(frame_out)
                done += 1
                tick(done / total)
            tail = keep


def seams(project, runs: list[dict]) -> list[dict]:
    """[{"at": seconds, "apart": number}]: how different the body is before and after every change of movement. Compared with real
    footage by eye: under 30 the change is not seen, from about 50 the melted pictures show a second pair of hands."""
    names = {run["pieces"][0]: run["pieces"] for run in runs}
    studies = {name: _whole(project, pieces) for name, pieces in names.items()}
    rows, first = _look_of(list(studies.values()))[0], dict(zip(studies, np.cumsum([0] + [len(s["loud"]) for s in studies.values()])))

    def around(run, at):
        name = run["pieces"][0]
        return rows[first[name] + np.clip(at + np.array([-3, 0, 3]), 0, len(studies[name]["loud"]) - 1)]
    at = np.cumsum([r["count"] for r in runs])
    return [{"at": round(int(t) / settings.FPS, 2), "apart": round(float(np.sqrt(((around(a, a["start"] + a["count"]) - around(b, b["start"])) ** 2).sum(1).mean())), 1)}
            for t, a, b in zip(at, runs, runs[1:])]


def describe(runs) -> str:
    return json.dumps([[r["pieces"][0][:24], round(r["start"] / settings.FPS, 2), round(r["count"] / settings.FPS, 2)] for r in runs])
