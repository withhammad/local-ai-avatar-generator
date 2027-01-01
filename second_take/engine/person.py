"""Where one person's voice and looks live, and how to use a face or a voice that was trained before, in another folder.

A linked face or voice is never changed and never copied: the app makes a folder of its own with links to the big files."""
import json
import shutil
from pathlib import Path

from .. import config
from ..store import avatar_dir, look_dir
from .face import media
from .face.project import Project, read_json, write_json


def voice_home(avatar: str) -> Path:
    return avatar_dir(avatar) / "voice"


def project_of(avatar: str, look: str) -> Project:
    """The trained face of one look. While a new one is being trained with other videos, the one before stays usable."""
    home = look_dir(avatar, look)
    for name in ("face", "face-before"):
        if (home / name / "done.json").exists():
            return Project.at(home / name, config.models())
    raise ValueError("this look is not trained yet")


def mouth_of(avatar: str, look: str, looks: list[dict]) -> Project:
    """Whose sound-to-mouth movement to use. It belongs to the person, not to the clothes, so the look with much more video knows it better."""
    own = project_of(avatar, look)
    given = look_dir(avatar, look) / "mouth"
    if given.exists():
        return Project.at(given, config.models())
    minutes = {x["id"]: (x["trained"] or {}).get("minutes") or 0 for x in looks if (x["trained"] or {}).get("steps")}
    best = max(minutes, key=minutes.get, default=look)
    if minutes.get(best, 0) > 1.5 * minutes.get(look, 0):
        try:
            return project_of(avatar, best)
        except ValueError:
            pass
    return own


def _links(source: Path, target: Path, pattern: str) -> int:
    target.mkdir(parents=True, exist_ok=True)
    found = [f for f in sorted(source.glob(pattern)) if f.is_file() and not f.name.startswith(".") and ".part" not in f.name]
    for file in found:
        (target / file.name).symlink_to(file.resolve())
    return len(found)


def _has(folder: Path, *names: str) -> bool:
    return all(next(folder.glob(name), None) for name in names)


def found_in(folder: str) -> dict:
    """Trained faces and voices in this folder or one or two levels below it. Nothing is opened for writing."""
    top = Path(folder).expanduser()
    if not top.is_absolute() or not top.is_dir():
        raise ValueError("this folder does not exist. Copy the whole path, for example /Users/you/avatars")
    faces, voices = [], []
    for place in [top, *sorted(p for p in top.glob("*") if p.is_dir()), *sorted(p for p in top.glob("*/*") if p.is_dir())]:
        if place.name.startswith(".") or place.is_symlink():
            continue
        if (place / "renderer" / "last.pt").is_file() and _has(place, "shape_model.npz", "manifest.json", "holdout.json", "clips/*.mp4", "crops/*.npy"):
            clips = [c for c in sorted((place / "clips").glob("*.mp4")) if not c.name.startswith(".") and ".part" not in c.name]
            try:
                info = media.probe(clips[0])
                seconds = sum(p["length"] for e in read_json(place / "manifest.json", {}).values() for p in e["pieces"])
            except (ValueError, KeyError, IndexError):
                continue
            faces.append({"folder": str(place), "name": place.name, "videos": len(clips), "minutes": round(seconds / 60, 1), "width": info.width,
                          "height": info.height, "motion": _has(place, "motion_s*.pt"), "picture": _small_picture(clips[0])})
        for file in sorted(place.glob("*.pt")):
            if file.with_suffix(".wav").is_file():
                voices.append({"file": str(file), "name": file.stem})
    return {"folder": str(top), "faces": faces, "voices": voices}


def _small_picture(clip: Path) -> str:
    """One picture of the video, small, as text, so no file outside the data folder has to be served."""
    import base64

    import cv2
    frame = media.frame_at(clip, 20)
    scale = 240 / min(frame.shape[:2])
    done = cv2.imencode(".jpg", cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    return f"data:image/jpeg;base64,{base64.b64encode(done).decode()}"


def link_face(source: str, motion: str | None, home: Path) -> dict:
    """Use the face in the folder `source`. `motion`: another folder with the mouth movement, when it was learned there."""
    import torch
    folder = Path(source).expanduser()
    if not folder.is_dir():
        raise ValueError("this folder does not exist")
    if not _has(folder, "shape_model.npz", "manifest.json", "holdout.json", "clips/*.mp4", "crops/*.npy"):
        raise ValueError("this is not the folder of a trained face. It should hold “clips”, “crops” and “renderer”")
    if not (folder / "renderer" / "last.pt").is_file():
        raise ValueError("this face is not trained yet: there is no “renderer/last.pt” in the folder")
    other = Path(motion).expanduser() if motion else None
    if other and not _has(other, "motion_s*.pt", "shape_model.npz"):
        raise ValueError("there is no mouth movement in the second folder (“motion_s0.pt” and “shape_model.npz”)")
    if not other and not _has(folder, "motion_s*.pt"):
        raise ValueError("the mouth movement is missing in this folder. Choose the folder where it was learned as well")
    try:
        steps = int(torch.load(folder / "renderer" / "last.pt", map_location="cpu", weights_only=True, mmap=True)["step"])
    except Exception as error:
        raise ValueError("the trained file in this folder cannot be read by this app") from error
    for name in ("face", "mouth"):
        shutil.rmtree(home / name, ignore_errors=True)               # removes links, never the files behind them
    project = Project.at(home / "face", config.models())
    project.create()
    for name in ("clips", "crops", "audio"):
        _links(folder / name, project.root / name, "*")
    _links(folder, project.root, "motion_s*.pt"), _links(folder, project.root, "shape_model.npz"), _links(folder / "renderer", project.renderer_dir, "last.pt")
    for name in ("manifest.json", "holdout.json", "rejected.json"):
        if (folder / name).exists():
            shutil.copyfile(folder / name, project.root / name)
    kept = project.cache_dir / "landmarks"
    kept.mkdir(parents=True, exist_ok=True)
    for file in (folder / "cache" / "landmarks").glob("*.npz"):       # small, and new ones are written next to them
        if ".part" not in file.name:
            shutil.copyfile(file, kept / file.name)
    if other and other.resolve() != folder.resolve():
        _links(other, home / "mouth", "motion_s*.pt"), _links(other, home / "mouth", "shape_model.npz")
    clips = project.clips()
    if not clips:
        raise ValueError("there are no usable videos in this folder")
    from . import label
    info, seconds = media.probe(clips[0]), sum(p["length"] for e in read_json(project.manifest_file, {}).values() for p in e["pieces"])
    label.poster(clips[0], home / "poster.jpg")
    found = {"steps": steps, "minutes": round(seconds / 60, 1), "width": info.width, "height": info.height}
    write_json(project.root / "done.json", {**found, "linked": str(folder)})
    return found


def link_voice(file: str, home: Path, looks: list[Project]) -> dict:
    """Use a trained voice (a .pt file with a .wav sample of the same name beside it), or only a sample (.wav)."""
    import librosa
    import numpy as np

    from .voice import learn, sound
    path = Path(file).expanduser()
    if path.suffix.lower() not in (".pt", ".wav") or not path.is_file():
        raise ValueError("choose a trained voice (.pt) or a sample of the voice (.wav)")
    sample = path.with_suffix(".wav")
    if not sample.is_file():
        raise ValueError(f"next to the voice there should be a short sample with the same name: {sample.name}")
    if path.suffix.lower() == ".pt":
        import torch
        try:
            names = torch.load(path, map_location="cpu", weights_only=True, mmap=True).keys()
        except Exception as error:
            raise ValueError("this voice file cannot be read by this app") from error
        if not all(n.startswith("tfmr.") and n.endswith((".A", ".B")) for n in names):
            raise ValueError("this is not a voice this app can use: it should be a LoRA for Chatterbox")
    wave = librosa.load(sample, sr=sound.RATE)[0]
    if len(wave) < 5 * sound.RATE:
        raise ValueError("the sample is too short: at least 5 seconds are needed")
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    (home / "sample.wav").symlink_to(sample.resolve())
    if path.suffix.lower() == ".pt":
        (home / "voice.pt").symlink_to(path.resolve())
    # the tone of the person's own recordings, so the voice fits the videos
    some = [sound.load(c)[:20 * sound.RATE] for p in looks[:3] for c in p.clips()[:5]] or [wave]
    np.save(home / "tone.npy", np.mean([sound.spectrum(w) for w in some if len(w) > sound.RATE], 0))
    (home / "energy.json").write_text(json.dumps({"energy": round(learn.energy_of(sound.liveliness(wave)), 3)}))
    found = {"kind": "trained" if path.suffix.lower() == ".pt" else "copied", "minutes": None, "linked": str(path), "sources": []}
    (home / "ready.json").write_text(json.dumps(found))
    return found
