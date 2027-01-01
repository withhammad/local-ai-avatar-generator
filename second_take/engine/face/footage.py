# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Check raw footage, and turn it into clips of settings.FPS that the other stages read."""
import hashlib
import math
import os
import re
import shutil
from pathlib import Path

from . import media, settings
from .project import read_json, write_json

SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
LONGEST_CLIP = 120.0       # seconds; longer recordings are cut into pieces so that whole pieces can be held out
_PIECES, _SHORT_PIECE = 10, 8.0     # aim for this many pieces, as long as they stay this long in seconds


def find(folder) -> list[Path]:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise ValueError("the folder with your videos is missing")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES and not p.name.startswith("."))
    if not files:
        raise ValueError("there are no videos to learn from yet. Add at least one")
    return files


def problems(info: media.VideoInfo) -> tuple[list[str], list[str]]:
    """(errors, warnings) that follow from the file's own description."""
    errors, warnings = [], []
    if not info.audio:
        errors.append("no sound: the model learns from the voice")
    if info.hdr:
        errors.append("HDR video: export it as SDR (standard dynamic range) first")
    if info.duration < settings.MIN_CLIP_SECONDS:
        errors.append(f"shorter than {settings.MIN_CLIP_SECONDS:g} s")
    if abs(info.average_fps - settings.FPS) > 0.05:
        warnings.append(f"{info.average_fps:.2f} fps, will be converted to {settings.FPS}; movement may be less even")
    if min(info.width, info.height) < 720:
        warnings.append(f"only {info.width}x{info.height}")
    return errors, warnings


def _pieces(durations, longest: float) -> int:
    return sum(len(cuts(d, longest)) for d in durations)


def clip_length(durations) -> float:
    """Longest piece to cut. Whole pieces are kept out of training as a test, so short footage is cut finer: then the test
    takes a small part of it, not half."""
    length = LONGEST_CLIP
    for wanted, shortest in ((_PIECES, _SHORT_PIECE), (settings.MIN_CLIPS, settings.MIN_CLIP_SECONDS)):
        while _pieces(durations, length) < wanted and length > shortest:
            length = max(length * 0.9, shortest)
    return length


def cuts(duration: float, longest: float) -> list[tuple[float, float]]:
    """(start, length) of equal pieces on whole frames: at most `longest` each, unless that would make them too short."""
    count = max(1, min(math.ceil(duration / longest - 1e-6), int(duration // settings.MIN_CLIP_SECONDS)))
    edges = [round(duration * i / count * settings.FPS) / settings.FPS for i in range(count + 1)]
    return [(a, b - a) for a, b in zip(edges, edges[1:])]


def _as_is(info: media.VideoInfo) -> bool:
    return (info.path.suffix.lower() == ".mp4" and info.codec == "h264" and info.pixel_format == "yuv420p"
            and info.rotation == 0 and abs(info.fps - settings.FPS) < 1e-3 and abs(info.average_fps - settings.FPS) < 1e-2
            and info.matrix in ("", "unknown", "bt709") and info.color_range != "pc" and info.start_gap < 0.02)


def write_clip(info: media.VideoInfo, start: float, length: float, target: Path) -> None:
    """One clip at settings.FPS with bt709 colours. Files that already fit are copied unchanged."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.stem}.part.mp4")
    if start == 0 and abs(length - info.duration) < 0.1 and _as_is(info):
        shutil.copyfile(info.path, part)
    else:
        picture = (f"fps={settings.FPS}:start_time=0,scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv:"
                   "flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p")
        media.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", info.path,
                   "-map", "0:v:0", "-map", "0:a:0", "-vf", picture, "-af", "aresample=async=1:first_pts=0",
                   "-c:v", "libx264", "-preset", "medium", "-crf", 12, *media.BT709, "-c:a", "aac", "-b:a", "256k",
                   "-map_metadata", "-1", part])
    os.replace(part, target)


def _stem(path: Path, taken) -> str:
    """A clean name that no other recording uses, also on disks that ignore upper and lower case."""
    clean = re.sub(r"_+", "_", re.sub(r"[^\w-]", "_", path.stem))[:80]
    names, stem, n = {t.split("__p")[0].casefold() for t in taken}, clean, 2
    while stem.casefold() in names:
        stem, n = f"{clean}_{n}", n + 1
    return stem


def _fingerprint(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _readable(folder) -> dict[str, media.VideoInfo]:
    """Usable files by content, so that a renamed or copied file counts once."""
    found = {}
    for path in find(folder):
        try:
            info = media.probe(path)
            errors, _ = problems(info)
        except ValueError as error:
            errors = [str(error)]
        if errors:
            print(f"skipped {path.name}: {'; '.join(errors)}", flush=True)
            continue
        key = _fingerprint(path)
        if key in found:
            print(f"skipped {path.name}: the same video as {found[key].path.name}", flush=True)
            continue
        found[key] = info
    return found


def convert(folder, project, tick=lambda share: None) -> None:
    """Fill project.clips_dir. Files seen before keep the pieces they were cut into, so reruns only add new footage."""
    manifest, infos = read_json(project.manifest_file, {}), _readable(folder)
    gone = [entry["file"] for key, entry in manifest.items() if key not in infos]
    if gone:
        raise ValueError(f"this project was made with videos that are missing from {folder} or have changed: {', '.join(gone)}. "
                         "Put them back, or train again from the start")
    length = clip_length([i.duration for i in infos.values()])
    for done, (key, info) in enumerate(infos.items(), 1):
        if key not in manifest:
            stem = _stem(info.path, [p["clip"] for entry in manifest.values() for p in entry["pieces"]])
            pieces = cuts(info.duration, length)
            named = [{"clip": stem if len(pieces) == 1 else f"{stem}__p{i:03d}", "start": s, "length": n}
                     for i, (s, n) in enumerate(pieces, 1)]
            manifest = {**manifest, key: {"file": info.path.name, "pieces": named}}
            write_json(project.manifest_file, manifest)
        pieces = manifest[key]["pieces"]
        for piece in pieces:
            write_clip(info, piece["start"], piece["length"], project.clip(piece["clip"]))
        print(f"clips ready: {info.path.name} ({len(pieces)})", flush=True)
        tick(done / len(infos))
