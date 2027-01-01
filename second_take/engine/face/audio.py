# Adapted from the talking-head code by sanskarprajapati (MIT licence). See THIRD_PARTY_NOTICES.md.
"""Audio features for the motion networks, and a loudness curve for matching a voiceover to a clip."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from . import media, models, settings

_WINDOW_S, _STRIDE_S = 30, 20      # Whisper sees 30 s at a time; windows overlap so nothing breaks at the borders


def activity(path) -> np.ndarray:
    """Speech loudness per video frame, 0 (pause) to 1 (loud), slightly smoothed."""
    wave = media.read_audio(path, settings.SAMPLE_RATE)
    hop = settings.SAMPLE_RATE // settings.FPS
    if len(wave) < hop:
        raise ValueError(f"{path} is shorter than one video frame")
    frames = wave[: len(wave) // hop * hop].reshape(-1, hop)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-6)
    ceiling = np.percentile(level, 95)
    loud = np.clip((level - (ceiling - 35)) / 35, 0, 1).astype(np.float32)
    return gaussian_filter1d(loud, 2.0, mode="nearest")


def load_whisper(project, device):
    from transformers import WhisperFeatureExtractor, WhisperModel
    folder = models.require(project.models, "whisper-tiny")
    return WhisperModel.from_pretrained(folder).to(device).eval(), WhisperFeatureExtractor.from_pretrained(folder)


@torch.no_grad()
def _hidden_states(wave, whisper, extractor, device) -> torch.Tensor:
    """Every encoder layer: (steps, layers, width) at settings.AUDIO_RATE."""
    rate, sound = settings.AUDIO_RATE, settings.SAMPLE_RATE
    total = int(len(wave) / sound * rate)
    margin = (_WINDOW_S - _STRIDE_S) // 2 * rate
    chunks, start, done = [], 0, 0
    while done < total:
        piece = wave[start * sound // rate:][: _WINDOW_S * sound]
        mel = extractor(piece, return_tensors="pt", sampling_rate=sound).input_features
        hidden = whisper.encoder(mel.to(device, whisper.dtype), output_hidden_states=True).hidden_states
        states = torch.stack(hidden, 2)[0].float().cpu()
        available = min(len(states), total - start)
        end = available if start + available >= total else available - margin
        chunks.append(states[done - start: end])
        done = start + end
        start = done - margin
    return torch.cat(chunks)[:total]


def features(path, whisper, extractor, device) -> np.ndarray:
    """Whisper layers plus log loudness: (steps, layers * width + 1) float16."""
    wave = media.read_audio(path, settings.SAMPLE_RATE)
    hop = settings.SAMPLE_RATE // settings.AUDIO_RATE
    if len(wave) < 2 * hop:
        raise ValueError(f"{path} is too short to use")
    hidden = _hidden_states(wave, whisper, extractor, device).flatten(1).numpy()
    padded = np.pad(wave, (0, max(0, len(hidden) * hop - len(wave))))[: len(hidden) * hop]
    level = np.log10(np.sqrt((padded.reshape(-1, hop) ** 2).mean(1)) + 1e-4) + 2
    return np.concatenate([hidden, level[:, None]], 1).astype(np.float16)
