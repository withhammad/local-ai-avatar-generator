"""How long things take. Starts from times measured on an Apple M5 Pro, then learns from this computer's own runs."""
import json
import threading

from .. import config

# pictures, steps or seconds of speech per second of work, measured on an Apple M5 Pro with 48 GB
MEASURED = {
    "prepare": 45.0,        # pictures tracked and cut out
    "listen": 12.0,         # seconds of speech written down
    "voice_steps": 1.5,     # voice training steps
    "motion_steps": 25.0,   # sound-to-mouth training steps
    "face_steps": 4.2,      # picture training steps
    "speak": 0.5,           # seconds of speech made, one take
    "direct": 120.0,        # pictures of movement chosen and joined
    "cutout": 10.0,         # pictures cut out of the room
    "draw": 14.0,           # pictures with a new mouth
    "judge": 25.0,          # pictures looked at by the lip check
    "sharpen": 0.15,        # pictures made 4K
    "label": 40.0,          # pictures labelled and saved
}
FPS = 25
QUALITY = {"quick": 6000, "good": 15000, "best": 30000}     # picture training steps
VOICE_STEPS = 800
VOICE_MINUTES = 4.0          # with less speech than this the voice is copied from a sample instead of trained
MOTION_STEPS, MOTION_NETS = 1500, 3
POLISH_STEPS = 5000
_lock = threading.Lock()


def _file():
    return config.data() / ("speeds-cpu.json" if config.device() == "cpu" else "speeds.json")


def speeds() -> dict:
    try:
        return {**MEASURED, **json.loads(_file().read_text())}
    except (OSError, json.JSONDecodeError):
        return dict(MEASURED)


def known(name: str) -> bool:
    """Whether this computer has done this kind of work before."""
    try:
        return name in json.loads(_file().read_text())
    except (OSError, json.JSONDecodeError):
        return False


def learn(name: str, amount: float, seconds: float) -> None:
    """Remember how fast this computer really was (half old, half new, so one odd run does not count too much)."""
    if seconds < 1 or amount <= 0:
        return
    with _lock:
        try:
            mine = json.loads(_file().read_text())
        except (OSError, json.JSONDecodeError):
            mine = {}
        rate = amount / seconds
        mine[name] = rate if name not in mine else (mine[name] + rate) / 2
        _file().write_text(json.dumps(mine, indent=2))


def left(seen: list[tuple[float, float]], planned: float) -> float:
    """Seconds left in a stage. `seen` is (time, share done) of the last minute or so: the longer it is watched, the less the plan counts."""
    (start, first), (now, done) = seen[0], seen[-1]
    expected = planned * (1 - done)
    if now - start < 10 or done - first < 0.005:
        return expected
    trust = min(1.0, (now - start) / 60)
    return trust * (1 - done) * (now - start) / (done - first) + (1 - trust) * expected


def training(video_seconds: float, speech_seconds: float, quality: str, done_steps: int = 0, parts=()) -> list[dict]:
    """Stages of a training with expected seconds. `parts` are stages that are already finished."""
    s, pictures = speeds(), video_seconds * FPS
    steps = max(0, QUALITY[quality] - done_steps)
    voice = speech_seconds / s["listen"] + (VOICE_STEPS / s["voice_steps"] if speech_seconds >= VOICE_MINUTES * 60 else 15) + 30
    stages = [
        ("clips", "Getting your videos ready", pictures / s["prepare"] + 10),
        ("voice", "Learning your voice", voice),
        ("motion", "Learning how your mouth moves", MOTION_STEPS * MOTION_NETS / s["motion_steps"] + 15),
        ("face", "Learning your face", steps / s["face_steps"] + 20),
        ("test", "Testing on a video it has never seen", 60),
    ]
    return [{"id": i, "title": t, "seconds": round(2 if i in parts else n), "done": 0} for i, t, n in stages]


def linked(voice: bool) -> list[dict]:
    """A face that was trained in another folder only has to be tried."""
    stages = [("voice", "Trying your voice", 60)] if voice else []
    return [{"id": i, "title": t, "seconds": n, "done": 0} for i, t, n in [*stages, ("test", "Testing on a video it has never seen", 60)]]


def voice(speech_seconds: float) -> list[dict]:
    return [s for s in training(0, speech_seconds, "quick") if s["id"] == "voice"]


def video(speech_seconds: float, options: dict) -> list[dict]:
    s, pictures = speeds(), speech_seconds * FPS
    stages = [("voice", "Speaking your script", 30 + 3 * speech_seconds / s["speak"]),
              ("movement", "Choosing your movement", 15 + pictures / s["direct"])]
    if options.get("movement") != "natural":
        stages.append(("cutout", "Keeping the room still", pictures / s["cutout"]))
    if options.get("polish"):
        stages.append(("polish", "Extra training on this video", POLISH_STEPS / s["face_steps"] + 30))
    stages += [("lips", "Drawing your mouth", 15 + pictures / s["draw"]), ("check", "Checking words, lips and movement", 20 + pictures / s["judge"])]
    stages.append(("label", "Making it Full HD, with the AI label", 5 + pictures / s["label"]))
    return [{"id": i, "title": t, "seconds": round(n), "done": 0} for i, t, n in stages]


def bigger(seconds: float) -> list[dict]:
    """4K, made from the same pictures after the person said that the video is good."""
    s, pictures = speeds(), seconds * FPS
    return [{"id": "sharpen", "title": "Making every picture sharper", "seconds": round(pictures / s["sharpen"]), "done": 0},
            {"id": "label", "title": "Saving in 4K, with the AI label", "seconds": round(5 + 3 * pictures / s["label"]), "done": 0}]


def speech_seconds(script: str) -> float:
    """Rough speaking time: about 2.6 words a second, plus a short pause after each sentence."""
    words = len(script.split())
    return words / 2.6 + 0.25 * sum(script.count(c) for c in ".!?")
