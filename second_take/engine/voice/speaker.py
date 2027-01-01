"""Speaks a script in the learned voice. Every piece is said a few times; the take with the right words and the most life wins."""
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from . import sound, words


class Speaker:
    def __init__(self, home: Path, device):
        import torch
        from chatterbox.tts import ChatterboxTTS

        from ... import models
        from . import lora
        self._torch, self._device = torch, device
        self._voice = ChatterboxTTS.from_local(models.need("voice"), str(device))
        trained = (home / "voice.pt").exists()
        if trained:
            lora.merge(self._voice.t3, home / "voice.pt")
        energy = json.loads((home / "energy.json").read_text())["energy"]
        self._energy = float(np.clip(energy + 0.1, 0.4, 0.8)) if trained else float(np.clip(energy, 0.4, 0.65))
        self._voice.prepare_conditionals(str(home / "sample.wav"), exaggeration=self._energy)

    def _take(self, text: str, seed: int) -> np.ndarray:
        self._torch.manual_seed(seed)
        return self._voice.generate(text, exaggeration=self._energy, cfg_weight=0.5).cpu().numpy()[0]

    def say(self, script: str, takes: int = 3, seed: int = 0, tick=lambda share: None) -> tuple[np.ndarray, dict]:
        """(sound, {"words": spoken, "wrong": words that Whisper heard differently, "starts": seconds where a new piece begins})."""
        import librosa
        import soundfile
        parts, out, wrong, starts, length = words.groups(script), [], 0, [], 0
        if not parts:
            raise ValueError("there is nothing to say in this script")
        for k, (text, last) in enumerate(parts):
            best = None
            for n in range(takes + 4):
                wave = self._take(text, seed + 1000 * k + n)
                with tempfile.TemporaryDirectory() as folder:
                    file = Path(folder) / "take.wav"
                    soundfile.write(file, librosa.resample(wave, orig_sr=sound.RATE, target_sr=16000), 16000)
                    heard = words.listen([file])[0]
                score = (-words.differences(text, heard), sound.liveliness(wave))
                print(f"piece {k + 1} take {n + 1}: {-score[0]} words different, movement {score[1]:.1f}", flush=True)
                if best is None or score > best[0]:
                    best = (score, wave)
                tick((k + min(1, (n + 1) / takes)) / len(parts))
                if n >= takes - 1 and best[0][0] == 0:
                    break
            wrong -= best[0][0]
            edge = librosa.effects.trim(best[1], top_db=38)[1]
            out += [best[1][max(0, edge[0] - 600):edge[1] + 1800], np.zeros(int(sound.RATE * (0.4 if last else 0.12)), np.float32)]
            starts.append(round(length / sound.RATE, 2))
            length += len(out[-2]) + len(out[-1])
        return np.concatenate(out), {"words": len(re.findall(r"\S+", script)), "wrong": wrong, "starts": starts}
