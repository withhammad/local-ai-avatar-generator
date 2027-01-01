"""Is this computer strong enough, and is everything here that the app needs?"""
import os
import platform
import re
import shutil
import subprocess
import sys

from . import config, models


def _out(*command) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def chip() -> str:
    if sys.platform == "darwin":
        return _out("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    return (_out("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").splitlines() or [platform.processor() or platform.machine()])[0]


def memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return 0.0


def device() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


def ffmpeg_version() -> tuple[int, int] | None:
    found = re.search(r"ffmpeg version n?(\d+)\.(\d+)", _out("ffmpeg", "-hide_banner", "-version"))
    return (int(found[1]), int(found[2])) if found else None


def checks() -> list[dict]:
    """One entry per thing that matters: state is good, warn or bad; `fix` says what to do."""
    found = []

    def say(key, title, state, text, fix=None, command=None):
        found.append({"id": key, "title": title, "state": state, "text": text, "fix": fix, "command": command})

    kind, name = device(), chip()
    if kind == "mps":
        say("chip", "Chip", "good", f"{name}. Apple silicon is what this app was built and tested on.")
    elif kind == "cuda":
        say("chip", "Graphics card", "warn", f"{name}. The app will use it, but nobody has tested NVIDIA cards yet.",
            "It may work well. Please report what you see.")
    else:
        say("chip", "Chip", "bad", f"{name}. Training on this chip would take days.",
            "Use a Mac with Apple silicon (M1 or newer), or a PC with an NVIDIA card (not tested yet).")
    memory = memory_gb()
    say("memory", "Memory", "good" if memory >= 23 else "warn" if memory >= 15 else "bad", f"{memory:.0f} GB",
        None if memory >= 23 else "16 GB should work with other programs closed. The app was tested with 48 GB." if memory >= 15
        else "At least 16 GB is needed.")
    free = shutil.disk_usage(config.data()).free / 1e9
    need = sum(m.size for m in models.missing()) / 1e9 + 8
    say("disk", "Free space", "good" if free > need + 15 else "warn" if free > need else "bad", f"{free:.0f} GB free",
        None if free > need + 15 else f"Make room: about {need + 15:.0f} GB is comfortable.")
    version = ffmpeg_version()
    say("ffmpeg", "ffmpeg", "good" if version and version >= (5, 1) else "bad",
        f"Version {version[0]}.{version[1]}, reads and writes the videos." if version else "Not found. It reads and writes the videos.",
        None if version and version >= (5, 1) else "Install it, then press Check again.",
        None if version and version >= (5, 1) else "brew install ffmpeg")
    whisper = shutil.which("whisper-cli")
    say("whisper", "whisper.cpp", "good" if whisper else "bad", "Listens back to check every word." if whisper else "Not found. It listens back to check every word.",
        None if whisper else "Install it, then press Check again.", None if whisper else "brew install whisper-cpp")
    if sys.platform == "darwin":
        swift = shutil.which("swiftc")
        say("vision", "Apple Vision", "good" if swift else "warn", "Cuts you out of the room, so the room stands still." if swift
            else "Needs Apple's command line tools. Without them the room moves a little with your head.",
            None if swift else "Optional.", None if swift else "xcode-select --install")
    return found


def report() -> dict:
    found = checks()
    lacking = models.missing()
    ready = not lacking and not any(c["state"] == "bad" for c in found)
    return {"ready": ready, "checks": found, "device": device(), "chip": chip(), "memory": round(memory_gb()),
            "models": [{"id": m.id, "title": m.title, "job": m.job, "author": m.author, "licence": m.licence, "page": m.page,
                        "size": m.size, "needed": m.needed, "ready": m.ready(), "note": m.note,
                        "linked": config.model_path(m.id) is not None} for m in models.MODELS]}
