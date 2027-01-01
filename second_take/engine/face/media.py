# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""ffmpeg input and output. Frames are BGR uint8; the colour matrix is pinned to bt709 both ways."""
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

_TO_BGR = "scale=in_color_matrix=bt709:in_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=bgr24"
_TO_YUV = "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p"
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
_FIELDS = ("stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,duration,start_time,"
           "color_space,color_transfer,color_range:stream_tags=rotate:stream_side_data=rotation:format=duration")


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int           # as displayed, after rotation
    height: int
    fps: float
    average_fps: float   # differs from fps when the frame rate varies
    duration: float
    rotation: int
    codec: str
    pixel_format: str
    matrix: str
    transfer: str
    color_range: str
    audio: bool
    start_gap: float     # seconds between the start of the video and of the audio, or of the file

    @property
    def frames(self) -> int:
        return int(round(self.duration * self.fps))

    @property
    def hdr(self) -> bool:
        return self.transfer in ("arib-std-b67", "smpte2084")


def require_ffmpeg() -> None:
    missing = [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]
    if missing:
        raise ValueError(f"{' and '.join(missing)} not found: install ffmpeg first (macOS: brew install ffmpeg)")


def run(cmd) -> bytes:
    """Output of a command. Its own error text is passed on when it fails."""
    done = subprocess.run([str(c) for c in cmd], capture_output=True)
    if done.returncode:
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(f"{cmd[0]} failed: {lines[-1] if lines else f'exit code {done.returncode}'}")
    return done.stdout


def _rate(text) -> float:
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _last_packet(path) -> float:
    """Time of the last picture, for files that do not state their length, such as browser recordings."""
    times = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", path])
    return max((float(t) for t in re.findall(rb"\d+\.\d+", times)), default=0.0)


def probe(path) -> VideoInfo:
    data = json.loads(run(["ffprobe", "-v", "error", "-show_entries", _FIELDS, "-of", "json", path]))
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"no video stream in {path}")
    sound = next((s for s in streams if s.get("codec_type") == "audio"), None)
    side = [d["rotation"] for d in video.get("side_data_list", []) if "rotation" in d]
    rotation = int(side[0] if side else video.get("tags", {}).get("rotate", 0)) % 360
    width, height = video["width"], video["height"]
    if rotation % 180 == 90:
        width, height = height, width
    starts = [float(s.get("start_time") or 0) for s in (video, sound) if s]
    fps = _rate(video["r_frame_rate"])
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0) or _last_packet(path)
    return VideoInfo(
        Path(path), width, height, fps, _rate(video["avg_frame_rate"]) or fps, duration, rotation, video.get("codec_name", ""),
        video.get("pix_fmt", ""), video.get("color_space", ""), video.get("color_transfer", ""),
        video.get("color_range", ""), sound is not None, max(map(abs, starts)))


def read_frames(path, start: int = 0, count: int | None = None):
    """Yield frames [start, start + count), decoded frame-accurately."""
    info = probe(path)
    select = f"trim=start_frame={start}" + (f":end_frame={start + count}" if count else "")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf",
           f"{select},setpts=PTS-STARTPTS,{_TO_BGR}", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    size = info.width * info.height * 3
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size * 2)
    finished = False
    try:
        while len(buffer := process.stdout.read(size)) == size:
            yield np.frombuffer(buffer, np.uint8).reshape(info.height, info.width, 3)
        finished = True
    finally:
        process.stdout.close()
        if not finished:
            process.terminate()
        code = process.wait()
    if code:
        raise ValueError(f"ffmpeg could not read {path} to the end (exit code {code})")


def frame_at(path, index: int) -> np.ndarray:
    frame = next(read_frames(path, index, 1), None)
    if frame is None:
        raise ValueError(f"{path} has no frame {index}")
    return frame


def read_audio(path, rate: int) -> np.ndarray:
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", rate, "-f", "f32le", "-"])
    audio = np.frombuffer(raw, np.float32)
    if audio.size == 0:
        raise ValueError(f"no audio in {path}")
    return audio


class VideoWriter:
    """H.264 writer that adds the voiceover in the same pass. The file appears only once it is complete."""

    def __init__(self, path, width: int, height: int, fps: float, audio=None, crf: int = 14):
        self._path = Path(path)
        self._part = self._path.with_name(f"{self._path.stem}.part.mp4")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        if audio:
            cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "256k", "-shortest"]
        cmd += ["-vf", _TO_YUV, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), *BT709,
                "-movflags", "+faststart", str(self._part)]
        self._process = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as error:
            raise RuntimeError("ffmpeg stopped while writing the video; its message is above") from error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        try:
            self._process.stdin.close()
        except BrokenPipeError:
            pass                                # the exit code below reports it
        code = self._process.wait()
        if exc_type is None and code == 0:
            os.replace(self._part, self._path)
            return
        self._part.unlink(missing_ok=True)
        if exc_type is None:
            raise RuntimeError(f"ffmpeg could not write {self._path} (exit code {code})")
