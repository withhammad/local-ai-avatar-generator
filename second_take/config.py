"""Where things are. Everything is relative to this folder, so the whole project can be moved to another computer.

Optional file config.toml next to this package:

    [paths]
    data = "data"            # the person's videos, voice, avatars and finished videos
    models = "models"        # downloaded public models
    trained = ["/folder"]    # where faces and voices are that were trained before, offered when a look is added

    [engine]
    device = "cpu"           # work on the processor only and leave the graphics chip free; slower. Left out, the app chooses

    [models]                 # use files that are already on this computer instead of downloading them again
    voice = "/path/to/chatterbox/folder"
"""
import os
import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOST, PORT = "127.0.0.1", int(os.environ.get("SECOND_TAKE_PORT", "4310"))


@lru_cache
def file() -> dict:
    path = Path(os.environ.get("SECOND_TAKE_CONFIG", ROOT / "config.toml"))
    return tomllib.loads(path.read_text()) if path.exists() else {}


def _folder(name: str) -> Path:
    given = os.environ.get(f"SECOND_TAKE_{name.upper()}") or file().get("paths", {}).get(name, name)
    path = Path(given).expanduser()
    return path if path.is_absolute() else ROOT / path


def data() -> Path:
    path = _folder("data")
    if not path.exists():
        path.mkdir(parents=True)
        (path / ".gitignore").write_text("*\n")          # a likeness of a real person never goes into git
    return path


def models() -> Path:
    return _folder("models")


def trained_folders() -> list[str]:
    """Folders with faces and voices that were trained before, so the person does not have to type them."""
    given = file().get("paths", {}).get("trained", [])
    return [str(Path(f).expanduser()) for f in ([given] if isinstance(given, str) else given)]


def device() -> str | None:
    """The chip that was asked for by name, or None to let the app choose."""
    return os.environ.get("SECOND_TAKE_DEVICE") or file().get("engine", {}).get("device")


def model_path(name: str) -> Path | None:
    given = file().get("models", {}).get(name)
    return Path(given).expanduser() if given else None
