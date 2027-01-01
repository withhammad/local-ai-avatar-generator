"""Sound helpers: cutting speech at its pauses, and giving the finished voice the tone of the real recordings."""
import subprocess
from pathlib import Path

import numpy as np

RATE = 24000


def load(path, rate: int = RATE) -> np.ndarray:
    from ..face import media
    return np.array(media.read_audio(path, rate))


def cut(wave: np.ndarray, rate: int = RATE) -> list[tuple[int, int]]:
    """Pieces of 2 to 13 seconds that start and end in a pause."""
    import librosa
    talk, parts, now = librosa.effects.split(wave, top_db=38, frame_length=1024, hop_length=256), [], None
    for a, b in talk:
        long_enough = now and (now[1] - now[0]) / rate > 5 and (a - now[1]) / rate > 0.35
        if now and (b - now[0]) / rate <= 11 and not long_enough:
            now[1] = b
        else:
            if now:
                parts.append(now)
            now = [a, b]
    if now:
        parts.append(now)
    return [(max(0, a - int(0.05 * rate)), min(len(wave), b + int(0.1 * rate))) for a, b in parts if 2 <= (b - a) / rate <= 13]


def liveliness(wave: np.ndarray, rate: int = RATE) -> float:
    """How much the voice goes up and down, in semitones."""
    import librosa
    small = librosa.resample(wave, orig_sr=rate, target_sr=16000)
    pitch, _, _ = librosa.pyin(small, fmin=65, fmax=400, sr=16000, frame_length=1024)
    pitch = pitch[~np.isnan(pitch)]
    if len(pitch) < 10:
        return 0.0
    steps = 12 * np.log2(pitch / np.median(pitch))
    return float(np.percentile(steps, 95) - np.percentile(steps, 5))


def spectrum(wave: np.ndarray) -> np.ndarray:
    """Average loudness of every frequency while speaking, in dB."""
    import librosa
    power = np.abs(librosa.stft(wave, n_fft=2048, hop_length=512)) ** 2
    level = power.sum(0)
    power = power[:, level > np.percentile(level, 40)]
    return 10 * np.log10(power.mean(1) / power.mean() + 1e-9)


def finish(wave: np.ndarray, tone: np.ndarray, target: Path) -> None:
    """Match the tone of the real recordings (smoothly, at most 7 dB), then even out the level."""
    import soundfile
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import fftconvolve, firwin2
    frequency = np.fft.rfftfreq(2048, 1 / RATE)
    change = tone - spectrum(wave)
    octave = np.log2(np.maximum(frequency, 30))
    even = np.linspace(octave[1], octave[-1], 400)
    change = np.interp(octave, even, gaussian_filter1d(np.interp(even, octave, change), 14))
    change = np.clip(change - np.interp(500, frequency, change), -6, 7)
    change[frequency < 70] = -12
    change[frequency > 10500] = np.minimum(change[frequency > 10500], 0)
    shape = firwin2(2049, np.r_[0, frequency[1:-1], RATE / 2], 10 ** (change / 20), fs=RATE)
    out = fftconvolve(wave, shape, mode="same")
    out = out / (np.abs(out).max() * 1.2 + 1e-9)
    raw, part = target.with_suffix(".raw.wav"), target.with_suffix(".part.wav")
    soundfile.write(raw, out, RATE)
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af",
                           "acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120:makeup=3dB,deesser=i=0.25,"
                           f"loudnorm=I=-16:TP=-1.5:LRA=7,aresample={RATE}", "-ac", "1", str(part)], capture_output=True, text=True)
    raw.unlink(missing_ok=True)
    if done.returncode:
        raise ValueError("the sound could not be finished. Is there enough free space on the disk?")
    part.replace(target)
