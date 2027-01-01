"""The last step of every video: a visible note that it was made with AI, the same note inside the file, and the cover picture.
There is no setting to leave this out."""
import subprocess
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from .. import NAME
from .face import media

TEXT = "Made with AI"
NOTE = "AI-generated video. The face movement and the voice were made by a computer, with the consent of the person shown."


def _tag(width: int, height: int) -> Image.Image:
    """Dark glass with white letters: readable on every background, small enough not to disturb."""
    size = max(13, round(min(width, height) * 0.03))
    font = ImageFont.load_default(size * 4)                   # drawn four times bigger, then made smaller for smooth edges
    left, top, right, bottom = font.getbbox(TEXT)
    pad_x, pad_y = size * 2.2, size * 1.5
    image = Image.new("RGBA", (round(right - left + 2 * pad_x), round(bottom - top + 2 * pad_y)))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, image.width - 1, image.height - 1), image.height / 2, (12, 14, 18, 150))
    draw.text((pad_x - left, pad_y - top), TEXT, (255, 255, 255, 235), font)
    return image.resize((round(image.width / 4), round(image.height / 4)), Image.LANCZOS)


def full_hd(info) -> tuple[int, int]:
    """Full HD for everything that was filmed smaller, in the same shape. Bigger pictures stay as they are."""
    if min(info.width, info.height) >= 1080:
        return info.width, info.height
    scale = 1080 / min(info.width, info.height)
    width, height = (round(v * scale / 2) * 2 for v in (info.width, info.height))
    for w, h in ((1080, 1920), (1920, 1080)):
        if abs(width - w) <= 16 and abs(height - h) <= 16:                # a cut-out can be a few pixels off
            return w, h
    return width, height


def add(source, target: Path, tick=lambda share: None, crf: int = 16, size: tuple[int, int] | None = None, loud: bool = False) -> None:
    """`size`: make the picture this big, a little sharper and with light grain, so skin looks like skin. `loud`: the level phones and social apps expect."""
    info = media.probe(source)
    width, height = size or (info.width, info.height)
    bigger = f"scale={width}:{height}:flags=lanczos,unsharp=5:5:0.6:3:3:0,noise=c0s=3:c0f=t," if (width, height) != (info.width, info.height) else ""
    tag, edge = target.with_name("label.png"), round(min(width, height) * 0.035)
    _tag(width, height).save(tag)
    sound = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000", "-c:a", "aac", "-b:a", "192k"] if loud else ["-c:a", "copy"]
    part = target.with_name(f"{target.stem}.part.mp4")
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-progress", "pipe:1", "-i", str(source), "-i", str(tag), "-filter_complex",
         f"[0:v]{bigger}format=yuv420p[a];[a][1:v]overlay={edge}:{edge}:format=auto,format=yuv420p[v]", "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-preset", "medium",
         "-crf", str(crf), *media.BT709, *sound, "-movflags", "+faststart", "-metadata", f"comment={NOTE}", "-metadata",
         f"description={NOTE}", "-metadata", f"encoded_by={NAME}", "-metadata", "genre=AI-generated", str(part)],
        stdout=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            if line.startswith("frame="):
                tick(int(line[6:]) / max(info.frames, 1))
        code = process.wait()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    finally:
        process.stdout.close()
        tag.unlink(missing_ok=True)
    if code:
        part.unlink(missing_ok=True)
        raise ValueError("the finished video could not be saved. Is there enough free space on the disk?")
    part.replace(target)


def poster(video, target: Path) -> None:
    info = media.probe(video)
    frame = media.frame_at(video, min(20, max(info.frames - 1, 0)))
    scale = min(1, 720 / min(info.width, info.height))
    cv2.imwrite(str(target), cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
