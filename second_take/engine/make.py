"""Script -> talking video in Full HD, then 4K when the person says it is good. Each step leaves one file, so a stopped video goes on where it was."""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .. import config
from ..store import video_dir
from . import cutout, events, label, lipcheck, mouth, movement, person, plan, polish, sharpen
from .face import devices, landmarks, media
from .face.project import read_json, write_json
from .train import free
from .voice import sound, words
from .voice.speaker import Speaker

APART = 30               # how different the body may be on both sides of a change before a person can see it (see movement.seams)


def _before(ticket: dict) -> list[dict]:
    """The movement of the last three videos in the same clothes."""
    out = []
    for key in ticket["context"].get("before", []):
        out += read_json(config.data() / "videos" / key / "movement.json", [])
    return out


def run(ticket: dict) -> dict:
    begun, video = time.time(), ticket["context"]["video"]
    home, options, script = video_dir(ticket["video"]), video["options"], video["script"]
    avatar, look = video["avatar"], video["look"]
    project, device = person.project_of(avatar, look), devices.pick(config.device())
    sayer = person.mouth_of(avatar, look, ticket["context"]["looks"])
    calm, voice_home = options.get("movement") != "natural", person.voice_home(avatar)
    events.say(stages=plan.video(plan.speech_seconds(script), options))

    events.stage("voice")
    voice = home / "voice.wav"
    if not voice.exists():
        start = time.time()
        wave, said = Speaker(voice_home, device).say(script, seed=int(ticket["video"][:5], 16), tick=lambda s: events.stage("voice", 0.98 * s))
        plan.learn("speak", 3 * len(wave) / sound.RATE, time.time() - start)
        write_json(home / "words.json", said)
        sound.finish(wave, np.load(voice_home / "tone.npy"), voice)
        events.stage("voice", 1)                              # from here on the person can listen to it
        free()
    said = read_json(home / "words.json", {"words": len(script.split()), "wrong": 0, "starts": []})
    length = media.read_audio(voice, 16000).size / 16000
    events.say(stages=plan.video(length, options))            # now the real length is known, so the time left is better

    events.stage("movement")
    guide, chosen = home / "guide.mp4", home / "movement.json"
    if not guide.exists():
        start = time.time()
        runs = movement.choose(project, voice, ticket["video"], calm, said["starts"], _before(ticket), lambda s: events.stage("movement", 0.6 * s))
        write_json(chosen, runs)
        print(f"movement: {movement.describe(runs)}", flush=True)
        movement.join(project, runs, guide, options.get("shape") == "upright", lambda s: events.stage("movement", 0.6 + 0.4 * s))
        plan.learn("direct", length * plan.FPS, time.time() - start)
    landmarks.track(guide, project)

    cuts = home / "cuts.mkv"
    if calm:
        events.stage("cutout")
        start = time.time()
        if not cuts.exists() and cutout.make(guide, cuts, lambda s: events.stage("cutout", s)):
            plan.learn("cutout", length * plan.FPS, time.time() - start)
    renderer = None
    if options.get("polish"):
        events.stage("polish")
        renderer = polish.train(project, guide, home, device, plan.POLISH_STEPS, lambda s, left=None: events.stage("polish", s, left))
        free()

    events.stage("lips")
    drawn, asked = home / "drawn.mp4", home / "asked.npy"
    if not drawn.exists() or not asked.exists():
        timing = [read_json(p.root / "timing.json", None) for p in (sayer, project)]          # the camera the mouth was learned from may save sound late
        start, delay = time.time(), next((t["delay"] for t in timing if t), 0)
        wanted = mouth.speak(project, guide, voice, drawn, device, calm=mouth.CALM if calm else 1, cuts=cuts if calm and cuts.exists() else None,
                             delay=delay, renderer=renderer, sayer=sayer, tick=lambda s: events.stage("lips", s))
        np.save(asked, wanted)
        plan.learn("draw", length * plan.FPS, time.time() - start)
        free()

    events.stage("check")
    checked = home / "check.json"
    if not checked.exists():
        write_json(checked, _check(drawn, script, np.load(asked), project, read_json(chosen, []), length))
    found = json.loads(checked.read_text())
    print(f"checks: {found}", flush=True)

    events.stage("label")
    start, final = time.time(), home / "final.mp4"
    label.add(drawn, final, lambda s: events.stage("label", s), size=label.full_hd(media.probe(drawn)), loud=True)
    label.poster(final, home / "poster.jpg")
    plan.learn("label", length * plan.FPS, time.time() - start)
    info = media.probe(final)
    for name in ("guide.mp4", "cuts.mkv", "asked.npy", "renderer.pt", "polish.jpg"):        # drawn.mp4 stays: 4K is made from it
        (home / name).unlink(missing_ok=True)
    shutil.rmtree(home / "polish", ignore_errors=True)
    return {"seconds": round(info.duration, 2), "width": info.width, "height": info.height, "made_in": round(time.time() - begun), **found}


def _check(drawn: Path, script: str, asked, project, runs, length) -> dict:
    """What a careful person would look at before showing the video to anybody: the words, the lips and every change of movement."""
    start = time.time()
    heard_file = drawn.with_name("heard.wav")
    media.run(["ffmpeg", "-v", "error", "-y", "-i", drawn, "-vn", "-ac", "1", "-ar", "16000", heard_file])
    heard = words.listen([heard_file])[0]                       # the whole video once more, not only the pieces
    heard_file.unlink(missing_ok=True)
    events.stage("check", 0.25)
    lips = lipcheck.follows(drawn, asked, project)
    events.stage("check", 0.4)
    joins = movement.seams(project, runs)
    events.stage("check", 0.55)
    judge = lipcheck.judge(drawn, project, tick=lambda s: events.stage("check", 0.55 + 0.45 * s))
    plan.learn("judge", length * plan.FPS, time.time() - start)
    return {"words": len(words.plain(script)), "wrong_words": words.differences(script, heard), "heard": heard, "lips": lips["lips"], "late": lips["late"],
            "judge": judge, "joins": [{**j, "visible": j["apart"] > APART} for j in joins]}


def bigger(ticket: dict) -> dict:
    """The same video in 4K. Nothing is spoken, chosen or drawn again."""
    if config.device() == "cpu":
        raise ValueError("4K needs the graphics chip, and this app is set to use the processor only. Take “device” out of config.toml and start the app again")
    begun, home = time.time(), video_dir(ticket["video"])
    drawn, big, final = home / "drawn.mp4", home / "big.mp4", home / "final_4k.mp4"
    if not drawn.exists():
        raise ValueError("the pictures for 4K are not there any more. Make the video once more first")
    info = media.probe(drawn)
    events.say(stages=plan.bigger(info.duration))
    events.stage("sharpen")
    start = time.time()
    if not big.exists():
        if not sharpen.make(drawn, home / "sharp", big, lambda s: events.stage("sharpen", s)):
            raise ValueError("this video is 4K already")
        plan.learn("sharpen", info.frames, time.time() - start)
    events.stage("label")
    label.add(big, final, lambda s: events.stage("label", s), crf=18, loud=True)
    done = media.probe(final)
    for file in (drawn, big):
        file.unlink(missing_ok=True)
    return {"width": done.width, "height": done.height, "made_in": round(time.time() - begun)}
