# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Footage -> training data: clips, face tracks, held-out list, shape model, stabilised crops and audio features."""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import align, audio, footage, landmarks, media, settings, shape
from .project import write_json


def _each(work, paths, project, jobs: int):
    """Run work(path, project) for every path, in `jobs` processes, in order."""
    if jobs <= 1:
        yield from (work(p, project) for p in paths)
        return
    pool = ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"))
    try:
        yield from pool.map(work, paths, [project] * len(paths))
    except BaseException:                       # stopped in the middle: unfinished clips start again next time
        helpers = list((pool._processes or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for helper in helpers:
            helper.terminate()
        raise
    pool.shutdown()


def _face_share(path: Path, project) -> float:
    try:
        return float(landmarks.track(path, project).valid.mean())
    except ValueError as error:
        if "no face" in str(error):
            return 0.0
        raise


def track_all(project, jobs: int = 1, tick=lambda share: None) -> None:
    """Track every clip and set aside those that rarely show a face."""
    paths = project.all_clips()
    rejected = {}
    for i, (path, share) in enumerate(zip(paths, _each(_face_share, paths, project, jobs)), 1):
        tick(i / len(paths))
        print(f"tracked {path.name}: face in {share:.0%} of frames", flush=True)
        if share < settings.MIN_FACE_SHARE:
            rejected = {**rejected, path.stem: round(share, 3)}
    write_json(project.rejected_file, rejected)
    if rejected:
        print(f"left out {len(rejected)} clips that show a face too rarely: {', '.join(rejected)}")


def pick_holdout(stems: list[str]) -> list[str]:
    """Whole clips kept out of training, the test clip first: about 5 %, at least two, spread evenly."""
    if len(stems) < settings.MIN_CLIPS:
        raise ValueError("your face is turned away or covered in too many of the videos. Add more videos where you look at the camera")
    count = max(2, round(len(stems) * 0.05))
    return [stems[int((i + 0.5) * len(stems) / count)] for i in range(count)]


def keep_holdout(project) -> None:
    """Decide the held-out clips once. Later runs keep the first choice, so nothing held out is ever trained on."""
    if not project.holdout_file.exists():
        write_json(project.holdout_file, pick_holdout([p.stem for p in project.clips()]))
    print(f"held out: {', '.join(project.holdout())}", flush=True)


def fit_shape(project) -> None:
    if project.shape_file.exists():
        return
    if any(project.crops_dir.glob("*.npz")):
        raise ValueError(f"{project.crops_dir} holds crops of another shape model; move it away first")
    tracks = [landmarks.track(p, project).points for p in project.training_clips()]
    reference = align.fit_reference(tracks)
    points = np.concatenate([align.apply(align.matrices(t, reference), t) for t in tracks])
    part = project.root / "shape_model.part.npz"
    shape.fit(points, reference).save(part)
    os.replace(part, project.shape_file)


def write_crops(path: Path, project) -> int:
    """Crops as a plain .npy that can be read in place, plus geometry. The .npz comes last and marks the clip as done."""
    done = project.crops_dir / f"{path.stem}.npz"
    if done.exists():
        return 0
    model, track = shape.ShapeModel.load(project.shape_file), landmarks.track(path, project)
    matrix, n = align.matrices(track.points, model.reference), len(track.points)
    project.crops_dir.mkdir(parents=True, exist_ok=True)
    crops = np.lib.format.open_memmap(project.crops_dir / f"{path.stem}.npy", "w+", np.uint8,
                                      (n, settings.SIZE, settings.SIZE, 3))
    for i, frame in enumerate(media.read_frames(path)):
        crops[i] = align.crop(frame, matrix[i])
    crops.flush()
    points = align.apply(matrix, track.points).astype(np.float32)
    part = project.crops_dir / f"{path.stem}.part.npz"
    np.savez(part, points=points, valid=track.valid, codes=model.encode(points))
    os.replace(part, done)
    return n


def write_audio(project, device) -> None:
    missing = [p for p in project.clips() if not (project.audio_dir / f"{p.stem}.npy").exists()]
    if not missing:
        return
    whisper, extractor = audio.load_whisper(project, device)
    project.audio_dir.mkdir(parents=True, exist_ok=True)
    for path in missing:
        part = project.audio_dir / f"{path.stem}.part"
        with part.open("wb") as handle:
            np.save(handle, audio.features(path, whisper, extractor, device))
        os.replace(part, project.audio_dir / f"{path.stem}.npy")


def prepare(folder, project, device, jobs: int = 1, tick=lambda share: None) -> float:
    """All of the above, and the minutes there are to train on. Safe to stop and start again: finished parts are kept."""
    project.create()
    footage.convert(folder, project, lambda s: tick(0.2 * s))
    track_all(project, jobs, lambda s: tick(0.2 + 0.5 * s))
    keep_holdout(project)
    fit_shape(project)
    paths = project.clips()
    for i, (path, frames) in enumerate(zip(paths, _each(write_crops, paths, project, jobs)), 1):
        print(f"crops {path.name}: {frames or 'already there'}", flush=True)
        tick(0.7 + 0.25 * i / len(paths))
    write_audio(project, device)
    tick(1)
    frames = sum(len(np.load(project.crops_dir / f"{p.stem}.npy", mmap_mode="r")) for p in project.training_clips())
    print(f"ready: {frames / settings.FPS / 60:.1f} minutes to train on, {len(project.holdout())} clips held out")
    return frames / settings.FPS / 60
