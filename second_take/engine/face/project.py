# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Where one person's footage, training data and checkpoints live."""
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Project:
    root: Path
    models: Path

    @staticmethod
    def at(root, models) -> "Project":
        return Project(Path(root).expanduser().resolve(), Path(models).expanduser().resolve())

    @property
    def clips_dir(self) -> Path:
        return self.root / "clips"

    @property
    def crops_dir(self) -> Path:
        return self.root / "crops"

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def shape_file(self) -> Path:
        return self.root / "shape_model.npz"

    @property
    def renderer_dir(self) -> Path:
        return self.root / "renderer"

    @property
    def renderer_file(self) -> Path:
        return self.renderer_dir / "last.pt"

    @property
    def manifest_file(self) -> Path:
        return self.root / "manifest.json"

    @property
    def rejected_file(self) -> Path:
        return self.root / "rejected.json"

    @property
    def holdout_file(self) -> Path:
        return self.root / "holdout.json"

    def motion_file(self, seed: int) -> Path:
        return self.root / f"motion_s{seed}.pt"

    def motion_files(self) -> list[Path]:
        return sorted(self.root.glob("motion_s*.pt"))

    def create(self) -> None:
        """Make the folder, and keep git away from it: footage and checkpoints are a likeness of a real person."""
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / ".gitignore").write_text("*\n")

    def all_clips(self) -> list[Path]:
        return sorted(p for p in self.clips_dir.glob("*.mp4")
                      if not p.name.startswith(".") and not p.name.endswith(".part.mp4"))

    def clips(self) -> list[Path]:
        """Every usable clip, in a fixed order."""
        rejected = set(read_json(self.rejected_file, {}))
        return [p for p in self.all_clips() if p.stem not in rejected]

    def holdout(self) -> list[str]:
        """Names of the clips kept out of training. The first is the test clip."""
        names = read_json(self.holdout_file, None)
        if names is None:
            raise ValueError(f"{self.root} is not prepared yet: prepare the videos first")
        return names

    def training_clips(self) -> list[Path]:
        held = set(self.holdout())
        return [p for p in self.clips() if p.stem not in held]

    def check_trained_on(self, stems, path: Path) -> None:
        """Refuse a checkpoint that saw other clips than those now prepared."""
        if sorted(stems) != [p.stem for p in self.training_clips()]:
            raise ValueError(f"{path} was trained before the footage changed. To train on the new footage, move this file "
                             "away and start that training again")

    def clip(self, stem: str) -> Path:
        return self.clips_dir / f"{stem}.mp4"


def read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is damaged ({error})") from error


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(part, path)
