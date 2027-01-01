"""The person's recordings -> their voice. With enough speech the voice is trained; with little it is copied from a sample."""
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np

from .. import plan
from . import sound, words
from .speaker import Speaker

_ACCUMULATE, _RATE = 4, 1e-4


def _sources(files: list[Path]) -> list:
    return sorted([f.name, f.stat().st_size] for f in files)


def ready(files: list[Path], home: Path, settled: bool = False) -> dict | None:
    """The voice that is there. `settled`: the person has used it, so more videos do not change it; it is only learned again when asked."""
    try:
        known = json.loads((home / "ready.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return known if settled or known.get("linked") or known["sources"] == _sources(files) else None


def learn(files: list[Path], home: Path, name: str, device, tick, settled: bool = False) -> dict:
    """Everything for one voice, into `home`. Returns {"kind": "trained" | "copied", "minutes": ...}."""
    if known := ready(files, home, settled):
        if not (home / "hello.wav").exists():
            _greet(home, name, device)
        tick(1)
        return known
    home.mkdir(parents=True, exist_ok=True)
    for file in ("sample.wav", "voice.pt"):              # a linked voice belongs to another folder: take the link away, never write through it
        if (home / file).is_symlink():
            (home / file).unlink()
    (home / "hello.wav").unlink(missing_ok=True)
    pieces = _pieces(files, home, lambda s: tick(0.05 * s), lambda s: tick(0.05 + 0.15 * s))
    speech = sum(p["seconds"] for p in pieces)
    if speech < 8:
        raise ValueError("there is too little clear English speech in your files. Add a recording in a quiet room, without music")
    _sample(pieces, home)
    train = speech >= plan.VOICE_MINUTES * 60 * 0.9 and len(pieces) >= 16
    added = home / "voice.pt"
    if train:
        _train(pieces, home, added, device, lambda s: tick(0.2 + 0.7 * s))
    else:
        added.unlink(missing_ok=True)
    tick(0.9 if train else 0.3)
    _greet(home, name, device)
    found = {"kind": "trained" if train else "copied", "minutes": round(speech / 60, 2), "sources": _sources(files)}
    (home / "ready.json").write_text(json.dumps(found))
    tick(1)
    return found


def _greet(home: Path, name: str, device) -> None:
    """The first words of the voice, so the person can hear it before anything else is made."""
    wave, _ = Speaker(home, device).say(f"Hi, I am {name}. This is how my voice sounds on this computer. What do you think?", takes=2)
    sound.finish(wave, np.load(home / "tone.npy"), home / "hello.wav")


def _pieces(files, home, cutting, listening) -> list[dict]:
    import librosa
    import soundfile
    folder, known = home / "pieces", home / "pieces.json"
    try:
        kept = json.loads(known.read_text())
        if kept["sources"] == _sources(files):
            return kept["pieces"]
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.wav"):
        old.unlink()
    pieces = []
    for i, file in enumerate(files):
        wave = sound.load(file)
        for k, (a, b) in enumerate(sound.cut(wave)):
            bit = wave[a:b]
            bit = np.clip(bit / (np.sqrt((bit ** 2).mean()) + 1e-9) * 0.08, -0.99, 0.99)
            soundfile.write(folder / f"{i:02d}_{k:03d}.wav", bit, sound.RATE)
            pieces.append({"file": f"{i:02d}_{k:03d}.wav", "source": i, "seconds": len(bit) / sound.RATE})
        cutting((i + 1) / len(files))
    begun = time.time()
    for at in range(0, len(pieces), 12):
        some = pieces[at:at + 12]
        for piece, text in zip(some, words.listen([folder / p["file"] for p in some])):
            piece["text"] = text
        listening(min(1, (at + 12) / len(pieces)))
    plan.learn("listen", sum(p["seconds"] for p in pieces), time.time() - begun)
    good = []
    for piece in pieces:
        speed = len(piece["text"]) / piece["seconds"]
        strange = re.search(r"[^\x00-\x7f’‘“”—–…$%€£é]|[\[(♪]", piece["text"])
        if len(piece["text"]) >= 8 and 6 < speed < 27 and not strange:            # music, other languages and noise fall out here
            piece["lively"] = round(sound.liveliness(librosa.load(folder / piece["file"], sr=sound.RATE)[0]), 2)
            good.append(piece)
    known.write_text(json.dumps({"sources": _sources(files), "pieces": good}))
    return good


def _sample(pieces, home) -> None:
    """A lively stretch of about 12 seconds from one recording, and the average tone of all of them."""
    import librosa
    import soundfile
    load = lambda p: librosa.load(home / "pieces" / p["file"], sr=sound.RATE)[0]
    usual = np.percentile([p["lively"] for p in pieces], 75)
    first = min([p for p in pieces if p["seconds"] >= 4] or pieces, key=lambda p: abs(p["lively"] - usual))
    same = [first] + sorted((p for p in pieces if p["source"] == first["source"] and p is not first), key=lambda p: abs(p["lively"] - usual))
    same += [p for p in pieces if p["source"] != first["source"]]
    out, total = [], 0.0
    for piece in same:
        out += [load(piece), np.zeros(int(0.15 * sound.RATE), np.float32)]
        total += piece["seconds"]
        if total >= 12:
            break
    soundfile.write(home / "sample.wav", np.concatenate(out), sound.RATE)
    some = random.Random(0).sample(pieces, min(40, len(pieces)))
    np.save(home / "tone.npy", np.mean([sound.spectrum(load(p)) for p in some], 0))
    (home / "energy.json").write_text(json.dumps({"energy": round(energy_of(float(usual)), 3)}))


def energy_of(lively: float) -> float:
    """Chatterbox's own scale: about 0.3 is calm, 0.9 is powerful."""
    return float(np.clip(0.3 + 0.05 * (lively - 4), 0.3, 0.9))


def _train(pieces, home, target: Path, device, tick) -> None:
    import librosa
    import torch
    import torch.nn.functional as F
    from chatterbox.models.t3.modules.cond_enc import T3Cond
    from chatterbox.tts import ChatterboxTTS, punc_norm

    from ... import models
    from . import lora
    random.seed(0), torch.manual_seed(0), np.random.seed(0)
    voice = ChatterboxTTS.from_local(models.need("voice"), str(device))
    net, hp, rows = voice.t3, voice.t3.hp, []
    for piece in pieces:
        wave, _ = librosa.load(home / "pieces" / piece["file"], sr=16000)
        with torch.no_grad():
            tokens, _ = voice.s3gen.tokenizer.forward([wave])
            speaker = torch.from_numpy(voice.ve.embeds_from_wavs([wave], sample_rate=16000)).mean(0)
        rows.append({**piece, "tokens": tokens.flatten().cpu(), "speaker": speaker.cpu(), "energy": energy_of(piece["lively"]),
                     "said": voice.tokenizer.text_to_tokens(punc_norm(piece["text"])).flatten().cpu()})
    held = rows[7::10] or rows[-2:]
    training = [r for r in rows if all(r is not h for h in held)]
    for p in net.parameters():
        p.requires_grad_(False)
    parameters = lora.add(net)
    net.to(device)

    def loss_of(row, learning=True):
        mates = [r for r in training if r["source"] == row["source"] and r is not row and r["seconds"] >= 3] or [r for r in training if r is not row]
        like = random.choice(mates) if learning else mates[0]
        given = T3Cond(speaker_emb=like["speaker"][None].to(device), cond_prompt_speech_tokens=like["tokens"][:150][None].to(device),
                       emotion_adv=torch.full((1, 1, 1), row["energy"], device=device))
        edge = lambda x, a, b: F.pad(F.pad(x, (1, 0), value=a), (0, 1), value=b)[None].to(device).long()
        text, speech = edge(row["said"], hp.start_text_token, hp.stop_text_token), edge(row["tokens"], hp.start_speech_token, hp.stop_speech_token)
        seen = net.text_emb(text)
        if learning and random.random() < 0.1:
            seen = seen * 0                                # sometimes without the text, as the model was made
        whole = torch.cat([net.prepare_conditioning(given), seen + net.text_pos_emb(text), net.speech_emb(speech) + net.speech_pos_emb(speech)], 1)
        hidden = net.tfmr(inputs_embeds=whole, use_cache=False).last_hidden_state[:, -speech.size(1):]
        return F.cross_entropy(net.speech_head(hidden[:, :-1]).flatten(0, 1), speech[:, 1:].flatten())

    def judge() -> float:
        net.eval()
        with torch.no_grad():
            return sum(loss_of(r, False).item() for r in held) / len(held)

    optimiser = torch.optim.AdamW(parameters, lr=_RATE, weight_decay=0.01, betas=(0.9, 0.99))
    steps, done, half = plan.VOICE_STEPS, 0, target.with_suffix(".half")
    same = [(r["file"], r["text"]) for r in rows]
    saved = torch.load(half, map_location="cpu", weights_only=True) if half.exists() else None
    if saved and [tuple(x) for x in saved["pieces"]] == same and target.with_suffix(".part").exists():     # it was stopped in the middle: go on there
        net.load_state_dict(saved["net"], strict=False)
        optimiser.load_state_dict(saved["optimiser"])
        done, best = saved["step"], saved["best"]
        random.seed(done)
        print(f"voice: going on at step {done}", flush=True)
    else:
        best = judge()
        print(f"voice: {len(training)} pieces to learn from, {len(held)} to check; before training {best:.4f}", flush=True)
        torch.save(lora.state(net), target.with_suffix(".part"))
    begun = time.time()
    for step in range(done + 1, steps + 1):
        net.train()
        (loss_of(random.choice(training)) / _ACCUMULATE).backward()
        if step % _ACCUMULATE == 0:
            for group in optimiser.param_groups:
                group["lr"] = _RATE * min(1, step / 100) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
        if step % 100 == 0:
            score = judge()
            print(f"voice step {step}: {score:.4f}", flush=True)
            if score < best:                               # only what also fits speech it never heard is kept
                best = score
                torch.save(lora.state(net), target.with_suffix(".part"))
            torch.save({"step": step, "best": best, "net": lora.state(net), "optimiser": optimiser.state_dict(), "pieces": same}, half.with_suffix(".new"))
            half.with_suffix(".new").replace(half)
        tick(step / steps)
    plan.learn("voice_steps", steps - done, time.time() - begun)
    target.with_suffix(".part").replace(target)
    half.unlink(missing_ok=True)
    del voice, net
    if device.type == "mps":
        torch.mps.empty_cache()
