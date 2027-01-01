"""Where the face models are: a folder, or single files named in config.toml."""
from pathlib import Path


def require(folder: Path, name: str) -> Path:
    from ... import models
    return models.need({"face_landmarker.task": "face", "whisper-tiny": "ears", "sd-vae-ft-mse": "eyes"}[name])
