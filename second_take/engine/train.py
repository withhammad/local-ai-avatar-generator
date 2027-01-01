"""Videos and voice -> an avatar that can say anything. Every finished part is kept, so training can stop and go on."""
import json
import os
import shutil
import time
from pathlib import Path

import torch

from .. import config
from ..store import look_dir
from . import events, label, lipcheck, mouth, person, plan
from .face import devices, evaluate, media, prepare, settings, train_motion, train_renderer
from .face.project import Project, read_json, write_json
from .voice import learn

_TEST_SECONDS = 12


def _place(home: Path, files: list[Path]) -> Path:
    """The folder to train in. Other videos than before mean a fresh start next to the old one."""
    face, before = home / "face", home / "face-before"
    now = sorted([f.name, f.stat().st_size] for f in files)
    if face.exists() and read_json(face / "sources.json", None) != now:
        if (face / "done.json").exists():
            shutil.rmtree(before, ignore_errors=True)
            face.rename(before)
        else:
            shutil.rmtree(face)
    face.mkdir(parents=True, exist_ok=True)
    write_json(face / "sources.json", now)
    return face


def _folder_of(files: list[Path], folder: Path) -> Path:
    """Only the clips that passed the check, as links: nothing is copied twice."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for file in files:
        (folder / file.name).symlink_to(file)
    return folder


def _steps(project: Project) -> int:
    if not project.renderer_file.exists():
        return 0
    return torch.load(project.renderer_file, map_location="cpu", weights_only=True, mmap=True)["step"]


def free() -> None:
    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _speech(context: dict) -> tuple[list[Path], float]:
    """The files the voice is learned from, and how many seconds somebody speaks in them."""
    role = "voice" if context["avatar"]["voice_mode"] == "recording" else "video"
    good = [c for c in context["clips"] if c["role"] == role and c["report"] and not c["report"]["errors"]]
    return [config.data() / c["file"] for c in good], sum(c["report"]["speech"] for c in good)


def learn_voice(ticket: dict) -> dict:
    """Learn the voice once more from everything there is now, or try a voice that was linked."""
    avatar, device = ticket["context"]["avatar"], devices.pick(config.device())
    speech, seconds = _speech(ticket["context"])
    home = person.voice_home(ticket["avatar"])
    if ticket["params"].get("again"):
        (home / "ready.json").unlink(missing_ok=True)
        ticket["params"]["again"] = False                    # going on after a stop must not begin from nothing
    events.say(stages=plan.voice(seconds))
    events.stage("voice")
    return {"voice": _for_screens(learn.learn(speech, home, avatar["name"], device, lambda s: events.stage("voice", s)))}


def _for_screens(voice: dict) -> dict:
    return {k: voice.get(k) for k in ("kind", "minutes", "linked")} | {"ready": True}


def run(ticket: dict) -> dict:
    begun, context = time.time(), ticket["context"]
    avatar, device = context["avatar"], devices.pick(config.device())
    look = next(x for x in context["looks"] if x["id"] == ticket["look"])
    home, voice_home = look_dir(avatar["id"], look["id"]), person.voice_home(avatar["id"])
    speech, spoken = _speech(context)
    settled = bool((avatar["voice"] or {}).get("ready"))
    known = learn.ready(speech, voice_home, settled)
    if look["linked"]:
        return _try_linked(avatar, home, voice_home, speech, known, device, begun)

    quality = ticket["params"]["quality"]
    good = [c for c in context["clips"] if c["look"] == look["id"] and c["report"] and not c["report"]["errors"]]
    videos = [config.data() / c["file"] for c in good]
    if not videos or not (speech or known):
        raise ValueError("there are no usable files to learn from")
    face = _place(home, videos)
    project, wanted = Project.at(face, config.models()), plan.QUALITY[quality]
    ready = [name for name, there in (("clips", (face / "minutes.json").exists()), ("voice", known),
                                      ("motion", len(project.motion_files()) == plan.MOTION_NETS)) if there]
    seconds, steps = sum(c["report"]["seconds"] for c in good), _steps(project)
    events.say(stages=plan.training(seconds, spoken, quality, steps, ready))

    events.stage("clips")
    start, helpers = time.time(), max(1, min(4, (os.cpu_count() or 2) // 4))
    minutes = prepare.prepare(_folder_of(videos, face / "footage"), project, device, helpers, lambda s: events.stage("clips", s))
    write_json(face / "minutes.json", minutes)
    if "clips" not in ready:
        plan.learn("prepare", seconds * plan.FPS, time.time() - start)
    free()

    events.stage("voice")
    voice = learn.learn(speech, voice_home, avatar["name"], device, lambda s: events.stage("voice", s), settled)
    free()

    events.stage("motion")
    start = time.time()
    for seed in settings.SEEDS:
        train_motion.train(project, seed, device, plan.MOTION_STEPS, tick=lambda s: events.stage("motion", (seed + s) / plan.MOTION_NETS))
    if "motion" not in ready:
        plan.learn("motion_steps", plan.MOTION_STEPS * plan.MOTION_NETS, time.time() - start)
    free()

    events.stage("face", steps / wanted if steps < wanted else 1)
    start = time.time()
    reached = train_renderer.train(project, device, wanted, tick=lambda s, left=None: events.stage("face", s, left))
    plan.learn("face_steps", reached - steps, time.time() - start)
    free()

    events.stage("test")
    lips = _test(project, None, home, device, lambda s: events.stage("test", s))
    write_json(face / "done.json", {"steps": reached, "lips": lips})
    shutil.rmtree(home / "face-before", ignore_errors=True)
    return {"face": {"steps": reached, "quality": quality, "minutes": round(minutes, 1), "lips": lips, "seconds": round(time.time() - begun)},
            "voice": _for_screens(voice)}


def _try_linked(avatar, home, voice_home, speech, voice_known, device, begun) -> dict:
    """Nothing is trained: only the voice says hello, and the mouth is tried on a video that was kept out of the training."""
    project = Project.at(home / "face", config.models())
    known = read_json(project.root / "done.json", None)
    if known is None:
        raise ValueError("the link to the trained face is gone. Delete this look and add it again")
    voice = not (voice_home / "hello.wav").exists() and (speech or voice_known)
    events.say(stages=plan.linked(bool(voice)))
    result = {}
    if voice:
        events.stage("voice")
        result["voice"] = _for_screens(learn.learn(speech, voice_home, avatar["name"], device, lambda s: events.stage("voice", s), bool(voice_known)))
        free()
    events.stage("test")
    lips = _test(project, Project.at(home / "mouth", config.models()) if (home / "mouth").exists() else None, home, device, lambda s: events.stage("test", s))
    return {**result, "face": {"steps": known["steps"], "minutes": known["minutes"], "lips": lips, "seconds": round(time.time() - begun)}}


def _shift(heard: dict | None) -> int:
    """How many pictures later the new mouth has to come. The mouth learned the timing of the camera: when that was early, this makes up for it."""
    return -heard["late"] if heard and heard["confidence"] >= 3 and abs(heard["late"]) <= 5 else 0


def _test(project: Project, sayer: Project | None, home: Path, device, tick) -> float:
    """Draw the mouth of a clip that was never trained on from its sound alone, and compare it with the real one."""
    real, folder = project.clip(project.holdout()[0]), project.root / "test"
    folder.mkdir(exist_ok=True)
    short, sound = folder / "real.mp4", folder / "sound.wav"
    media.run(["ffmpeg", "-v", "error", "-y", "-t", _TEST_SECONDS, "-i", real, "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264", "-crf", 12,
               *media.BT709, "-c:a", "aac", "-b:a", "256k", short])
    media.run(["ffmpeg", "-v", "error", "-y", "-i", short, "-vn", "-ac", "1", sound])
    heard = lipcheck.judge(short, project)                    # some cameras save picture and sound a little apart
    print(f"the camera's own timing: {heard}", flush=True)
    delay = _shift(heard)
    write_json(project.root / "timing.json", {"delay": delay, "judge": heard})
    tick(0.25)
    drawn = folder / "drawn.mp4"
    mouth.speak(project, short, sound, drawn, device, calm=1, delay=delay, sayer=sayer, tick=lambda s: tick(0.25 + 0.5 * s))
    found = evaluate.compare(drawn, short, project)
    print(f"test: {json.dumps(found)}", flush=True)
    tick(0.85)
    label.add(drawn, home / "test.mp4")
    for file in (short, sound, drawn):
        file.unlink(missing_ok=True)
    return max(0.0, found["mouth_open_r"])
