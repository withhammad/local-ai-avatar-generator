"""Look at one file the person added: is it usable, and if not, what should they do? Prints one line of JSON."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .face import align, landmarks, media, settings

SAMPLES = 10


def speech_seconds(path) -> float:
    """Seconds in which somebody speaks, from loudness alone."""
    wave = media.read_audio(path, 16000)
    hop = 320
    level = 20 * np.log10(np.sqrt((wave[: len(wave) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-7)
    top = np.percentile(level, 95)
    if top < -50:
        return 0.0
    return float((np.convolve(level > top - 30, np.ones(15) / 15, "same") > 0.3).sum() * hop / 16000)


def to_sdr(path: Path) -> Path | None:
    """HDR recordings (most iPhones) become normal ones with the converter that is part of macOS."""
    tool = Path("/usr/bin/avconvert")
    if not tool.exists():
        return None
    target = path.with_name(f"{path.stem}.sdr.mp4")
    done = subprocess.run([tool, "--source", path, "--output", target, "--preset", "Preset1920x1080", "--replace"], capture_output=True)
    return target if done.returncode == 0 and target.exists() and not media.probe(target).hdr else None


def with_length(path: Path) -> None:
    """Recordings made in a browser do not say how long they are. Write the same pictures and sound into a complete file."""
    said = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()
    try:
        if float(said) > 0.1:
            return
    except ValueError:
        pass
    part = path.with_name(f"{path.stem}.whole{path.suffix}")
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-c", "copy", part], capture_output=True)
    if done.returncode == 0 and part.exists():
        part.replace(path)
    else:
        part.unlink(missing_ok=True)


def sound(path: Path) -> dict:
    length = len(media.read_audio(path, 16000)) / 16000
    spoken = speech_seconds(path)
    errors = ["There is no speech in this recording."] if spoken < 1 else ["Too short: record at least 10 seconds."] if spoken < 8 else []
    return {"errors": errors, "warnings": [], "seconds": length, "speech": spoken}


def video(path: Path) -> dict:
    info, errors, warnings, out = media.probe(path), [], [], {}
    if info.hdr:
        made = to_sdr(path)
        if made:
            path.unlink()
            path, info = made, media.probe(made)
            out["file"] = str(made)
            warnings.append("This was an HDR video. It was changed to normal colours for you.")
        else:
            errors.append("HDR video. Record again with HDR switched off, or export it in normal colours (SDR).")
    if not info.audio:
        errors.append("No sound. The app learns from your voice and mouth together.")
    if info.duration < settings.MIN_CLIP_SECONDS:
        errors.append(f"Too short. Use clips of at least {settings.MIN_CLIP_SECONDS:.0f} seconds.")
    spans, faces, looks, best = [], 0, [], None
    detect = landmarks.detector(None, faces=2)
    for second in np.linspace(0.05, 0.95, SAMPLES) * info.duration:
        size = info.width * info.height * 3
        raw = media.run(["ffmpeg", "-v", "error", "-ss", f"{second:.2f}", "-i", path, "-frames:v", 1, "-an", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])
        if len(raw) < size:
            continue
        frame = np.frombuffer(raw[:size], np.uint8).reshape(info.height, info.width, 3)
        points = detect(frame)
        if points is None:
            continue
        faces = max(faces, detect.count)
        spans.append(float(align.eye_span(points[None])[0]))
        looks.append(clothes(frame, points))
        turn = abs(points[1, 0] - (points[33, 0] + points[263, 0]) / 2) / spans[-1]
        if best is None or turn < best[0]:
            best = (turn, frame)
    share, span = len(spans) / SAMPLES, float(np.median(spans)) if spans else 0.0
    if not spans:
        errors.append("No face found. Your whole face must be visible, looking at the camera.")
    elif share < settings.MIN_FACE_SHARE:
        warnings.append(f"Your face is hidden or turned away in about {1 - share:.0%} of it. Parts without a face are left out.")
    if faces > 1:
        errors.append("Two people are visible. Use videos with only one person.")
    if 0 < span < 60:
        warnings.append("Your face is very small, so the mouth will look soft. Come closer next time.")
    elif 0 < span < 90:
        warnings.append("Your face is a bit small. Closer is sharper.")
    if min(info.width, info.height) < 700:
        warnings.append(f"Low resolution ({info.width} x {info.height}).")
    if best is not None:
        import cv2
        frame = best[1]
        scale = 720 / max(frame.shape[:2])
        cv2.imwrite(str(path.with_suffix(".poster.jpg")), cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        out["poster"] = True
    return {**out, "errors": errors, "warnings": warnings, "seconds": info.duration, "speech": speech_seconds(path) if info.audio else 0.0,
            "width": info.width, "height": info.height, "fps": round(info.average_fps, 2), "face": round(span),
            "look": np.median(looks, 0).round(1).tolist() if looks else None}


def clothes(frame, points) -> list[float]:
    """Average colour just below the chin: enough to notice that one clip shows another outfit."""
    import cv2
    chin, span = points[152], np.linalg.norm(points[33] - points[263])
    y0, y1 = int(chin[1] + 1.1 * span), int(chin[1] + 2.0 * span)
    x0, x1 = int(chin[0] - 1.2 * span), int(chin[0] + 1.2 * span)
    patch = frame[max(0, y0):y1, max(0, x0):x1]
    if patch.size < 300:
        return [0.0, 0.0, 0.0]
    return cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0).tolist()


def main() -> None:
    path, role = Path(sys.argv[1]), sys.argv[2]
    try:
        with_length(path)
        report = video(path) if role == "video" else sound(path)
    except ValueError as error:
        print(error, file=sys.stderr)
        report = {"errors": ["This file could not be read. It may be damaged or of an unusual type."], "warnings": [], "seconds": 0, "speech": 0}
    print("@@" + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
