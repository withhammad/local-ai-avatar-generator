"""4K: half detail drawn by Real-ESRGAN, half the original picture, and a little grain, so skin still looks like skin."""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .. import models
from .face import media, settings

SHORT, _INPUT, _GROUP = 2160, 540, 20


def _size(info) -> tuple[int, int]:
    scale = SHORT / min(info.width, info.height)
    width, height = round(info.width * scale / 2) * 2, round(info.height * scale / 2) * 2
    for w, h in ((2160, 3840), (3840, 2160)):
        if abs(width - w) <= 32 and abs(height - h) <= 32:
            return w, h
    return width, height


def _finish(original, drawn, size, seed: int) -> np.ndarray:
    a, b = (cv2.resize(f, size, interpolation=cv2.INTER_LANCZOS4).astype(np.float32) for f in (original, drawn))
    out = 0.5 * a + 0.5 * b
    out += 0.5 * (out - cv2.GaussianBlur(out, (0, 0), 1.6))
    grain = np.random.default_rng(seed).normal(0, 2.2, out.shape[:2]).astype(np.float32)
    return np.clip(out + grain[..., None], 0, 255).round().astype(np.uint8)


def make(source, work: Path, target: Path, tick=lambda share: None) -> bool:
    """Write `target` in 4K with the sound of `source`. Finished groups are kept in `work`, so it can stop and go on.
    False when the video is that big already."""
    info = media.probe(source)
    if min(info.width, info.height) >= SHORT:
        return False
    program, size = models.need("sharp"), _size(info)
    small = min(1.0, _INPUT / min(info.width, info.height))
    work.mkdir(parents=True, exist_ok=True)
    groups = list(range(0, info.frames, _GROUP))
    for k, start in enumerate(groups):
        done = work / f"{k:04d}.mp4"
        if done.exists():
            continue
        todo, big = work / "todo", work / "big"
        for folder in (todo, big):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
        frames = [f.copy() for f in media.read_frames(source, start, _GROUP)]
        if not frames:
            groups = groups[:k]
            break
        for i, frame in enumerate(frames):
            cv2.imwrite(str(todo / f"{i:03d}.png"), cv2.resize(frame, None, fx=small, fy=small, interpolation=cv2.INTER_AREA) if small < 1 else frame)
        result = subprocess.run([str(program / "realesrgan-ncnn-vulkan"), "-i", str(todo), "-o", str(big), "-n", "realesrgan-x4plus", "-s", "4", "-f", "png"],
                                cwd=program, capture_output=True, text=True)
        drawn = [cv2.imread(str(big / f"{i:03d}.png")) for i in range(len(frames))]
        if result.returncode or any(d is None for d in drawn):
            print(result.stderr[-800:], flush=True)
            raise ValueError("the 4K step could not use the graphics chip. Close other big programs and press Try again")
        with media.VideoWriter(done, *size, settings.FPS, crf=12) as writer:
            for i, (frame, more) in enumerate(zip(frames, drawn)):
                writer.write(_finish(frame, more, size, start + i))
        tick((k + 1) / len(groups))
    names = work / "groups.txt"
    names.write_text("".join(f"file '{k:04d}.mp4'\n" for k in range(len(groups))))
    part = target.with_name(f"{target.stem}.part.mp4")
    media.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", names, "-i", source, "-map", "0:v", "-map", "1:a", "-c", "copy", part])
    part.replace(target)
    shutil.rmtree(work, ignore_errors=True)
    return True
