"""The person cut out of every picture, so the room can stand still while the head is calmed. Uses Apple Vision (macOS only)."""
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from .. import config
from .face import media

_SOURCE = Path(__file__).with_name("cutout.swift")
WIDE = 720               # the cut-outs are kept at this size; the edge of hair is soft anyway


def tool() -> Path | None:
    """The small helper program, built from cutout.swift the first time."""
    if sys.platform != "darwin" or not shutil.which("swiftc"):
        return None
    target = config.data() / "tools" / "cutout"
    if not target.exists() or target.stat().st_mtime < _SOURCE.stat().st_mtime:
        target.parent.mkdir(exist_ok=True)
        part = target.with_name("cutout.part")
        done = subprocess.run(["swiftc", "-O", "-o", str(part), str(_SOURCE)], capture_output=True, text=True)
        if done.returncode:
            print(f"the cut-out helper could not be built: {done.stderr[-500:]}", flush=True)
            return None
        part.replace(target)
    return target


def _size(info) -> tuple[int, int]:
    scale = min(1.0, WIDE / min(info.width, info.height))
    return round(info.width * scale / 2) * 2, round(info.height * scale / 2) * 2


def make(video, target: Path, tick=lambda share: None) -> bool:
    """Write `target`, a grey video without loss: white is the person. False when this computer cannot do it."""
    program, info = tool(), media.probe(video)
    if program is None:
        return False
    width, height = _size(info)
    part = target.with_name(f"{target.stem}.part.mkv")
    helper = subprocess.Popen([str(program), str(width), str(height)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", "25",
                               "-i", "-", "-c:v", "ffv1", str(part)], stdin=subprocess.PIPE)

    def feed():
        try:
            for frame in media.read_frames(video):
                small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                helper.stdin.write(cv2.cvtColor(small, cv2.COLOR_BGR2BGRA).tobytes())
        except BrokenPipeError:
            pass
        finally:
            helper.stdin.close()

    feeder, count = threading.Thread(target=feed, daemon=True), 0
    feeder.start()
    while len(head := helper.stdout.read(8)) == 8:
        w, h = struct.unpack("<ii", head)
        mask = np.frombuffer(helper.stdout.read(w * h), np.uint8).reshape(h, w)
        writer.stdin.write(_whole(cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)).tobytes())
        count += 1
        tick(count / max(info.frames, 1))
    feeder.join()
    writer.stdin.close()
    if helper.wait() or writer.wait() or not count:
        part.unlink(missing_ok=True)
        return False
    part.replace(target)
    return True


def _whole(mask) -> np.ndarray:
    """Only the biggest shape, without holes: a chair or a picture on the wall is not the person."""
    solid = (mask > 100).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if count < 2:
        return mask
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    near = cv2.dilate((labels == main).astype(np.uint8), np.ones((15, 15), np.uint8))
    out = np.where(near > 0, mask, 0).astype(np.uint8)
    outline, _ = cv2.findContours((labels == main).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, outline, -1, 255, cv2.FILLED)
    return np.maximum(out, cv2.erode(filled, np.ones((5, 5), np.uint8)))


def read(path, width: int, height: int):
    """The cut-outs again, one per picture, at the size of the video."""
    info = media.probe(path)
    size = info.width * info.height
    process = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, bufsize=size * 2)
    try:
        while len(data := process.stdout.read(size)) == size:
            yield cv2.resize(np.frombuffer(data, np.uint8).reshape(info.height, info.width), (width, height), interpolation=cv2.INTER_LINEAR)
    finally:
        process.stdout.close()
        process.terminate()
        process.wait()
