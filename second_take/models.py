"""The public models: what each one is for, who made it, its licence, and how to get it from its author's own page."""
import hashlib
import os
import shutil
import stat
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import config

_HF = "https://huggingface.co/{}/resolve/{}/{}"


@dataclass(frozen=True)
class File:
    name: str
    url: str
    sha256: str
    size: int
    unpack: bool = False


@dataclass(frozen=True)
class Model:
    id: str
    title: str
    job: str                       # what it does, in plain words
    author: str
    licence: str
    page: str
    files: tuple[File, ...]
    needed: bool = True
    note: str = ""
    single: bool = False           # the path is one file, not a folder
    check: tuple[str, ...] = field(default=())     # files that must exist; default: the downloaded ones

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def folder(self) -> Path:
        return config.models() / self.id

    def path(self) -> Path:
        """The folder (or the single file) the engine reads."""
        given = config.model_path(self.id)
        if given:
            return given
        return self.folder / self.files[0].name if self.single else self.folder

    def ready(self) -> bool:
        path = self.path()
        if self.single:
            return path.is_file()
        return all((path / name).exists() for name in (self.check or tuple(f.name for f in self.files)))


def _hf(repo, revision, name, sha256, size, target=None) -> File:
    return File(target or name, _HF.format(repo, revision, name), sha256, size)


_VOICE = ("ResembleAI/chatterbox", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18")
_EARS = ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af")
_EYES = ("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493")

MODELS = (
    Model("voice", "Chatterbox", "Speaks your script in your voice", "Resemble AI", "MIT",
          "https://huggingface.co/ResembleAI/chatterbox", (
              _hf(*_VOICE, "t3_cfg.safetensors", "914cb1696f47527fe8852ca8f1fe1fa63cb34f76f9c715e84e067b744dd0da81", 2129653744),
              _hf(*_VOICE, "s3gen.safetensors", "2b78103c654207393955e4900aac14a12de8ef25f4b09424f1ef91941f161d4e", 1056484620),
              _hf(*_VOICE, "ve.safetensors", "f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c", 5695784),
              _hf(*_VOICE, "conds.pt", "6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e", 107374),
              _hf(*_VOICE, "tokenizer.json", "d71e3a44eabb1784df9a68e9f95b251ecbf1a7af6a9f50835856b2ca9d8c14a5", 25470))),
    Model("words", "Whisper large-v3-turbo", "Listens back to check that every word is right", "OpenAI, converted by the whisper.cpp project",
          "MIT", "https://huggingface.co/ggerganov/whisper.cpp", (
              File("ggml-large-v3-turbo-q5_0.bin", _HF.format("ggerganov/whisper.cpp", "5359861c739e955e79d9a303bcbc70fb988958b1",
                   "ggml-large-v3-turbo-q5_0.bin"), "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2", 574041195),),
          single=True),
    Model("ears", "Whisper tiny", "Turns sound into mouth movement", "OpenAI", "MIT",
          "https://huggingface.co/openai/whisper-tiny", (
              _hf(*_EARS, "config.json", "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98", 1983),
              _hf(*_EARS, "preprocessor_config.json", "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666", 184990),
              _hf(*_EARS, "model.safetensors", "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395", 151061672))),
    Model("face", "Face Landmarker", "Finds your eyes, lips and jaw in every picture", "Google MediaPipe", "Apache-2.0",
          "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker", (
              File("face_landmarker.task", "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                   "face_landmarker.task", "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff", 3758596),), single=True),
    Model("eyes", "Image encoder ft-MSE", "Compares drawn and real pictures while training", "Stability AI", "MIT",
          "https://huggingface.co/stabilityai/sd-vae-ft-mse", (
              _hf(*_EYES, "config.json", "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e", 547),
              _hf(*_EYES, "diffusion_pytorch_model.safetensors", "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
                  334643276))),
    Model("sharp", "Real-ESRGAN", "Makes the finished video 4K", "Xintao Wang", "BSD-3-Clause",
          "https://github.com/xinntao/Real-ESRGAN", (
              File("realesrgan-macos.zip", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
                   "realesrgan-ncnn-vulkan-20220424-macos.zip", "", 51817124, True),),
          needed=False, check=("realesrgan-ncnn-vulkan", "models/realesrgan-x4plus.bin", "models/realesrgan-x4plus.param")),
    Model("judge", "SyncNet", "A second, independent opinion on lip match", "University of Oxford (Chung and Zisserman)",
          "Research use, CC Attribution", "https://www.robots.ox.ac.uk/~vgg/software/lipsync/", (
              File("syncnet_v2.model", "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model", "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442", 54573114),),
          needed=False, single=True,
          note="Its authors offer it for research. Leave it out if you make videos for a business."),
)
BY_ID = {m.id: m for m in MODELS}


def need(name: str) -> Path:
    """Path of a model that has to be there."""
    model = BY_ID[name]
    if not model.ready():
        raise ValueError(f"The model {model.title} is missing. Open “This computer” and get it first.")
    return model.path()


def missing() -> list[Model]:
    return [m for m in MODELS if m.needed and not m.ready()]


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(name: str, report=lambda done, total: None) -> None:
    """Get one model from its author's page. Every file with a known checksum is verified; a wrong file is not kept."""
    model, done = BY_ID[name], 0
    model.folder.mkdir(parents=True, exist_ok=True)
    for file in model.files:
        target = model.folder / file.name
        if target.exists() and (not file.sha256 or _digest(target) == file.sha256):
            done += file.size
            continue
        part = target.with_name(target.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(file.url, headers={"User-Agent": "local-avatar-studio", **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as source:
                have = have if source.status == 206 else 0
                with part.open("ab" if have else "wb") as sink:
                    got = have
                    while block := source.read(1 << 20):
                        sink.write(block)
                        got += len(block)
                        report(done + got, model.size)
        except OSError as error:
            raise ValueError(f"The download of {model.title} stopped: {error}. Try again, it goes on where it stopped.") from error
        if file.sha256 and _digest(part) != file.sha256:
            part.unlink()
            raise ValueError(f"The file for {model.title} is not the expected one, so it was not kept.")
        os.replace(part, target)
        if file.unpack:
            with zipfile.ZipFile(target) as archive:
                for member in archive.infolist():
                    if member.filename.startswith(("/", "..")) or ".." in Path(member.filename).parts:
                        raise ValueError(f"The package for {model.title} looks wrong, so it was not unpacked.")
                archive.extractall(model.folder)
            program = model.folder / "realesrgan-ncnn-vulkan"
            if program.exists():
                program.chmod(program.stat().st_mode | stat.S_IXUSR)
        done += file.size
    if not model.ready():
        raise ValueError(f"{model.title} was downloaded but something is missing in it.")


def remove(name: str) -> None:
    shutil.rmtree(BY_ID[name].folder, ignore_errors=True)
