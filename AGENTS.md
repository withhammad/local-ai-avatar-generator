# Second Take: guide for AI coding tools

Local AI avatar studio. A person trains a talking head on their own videos and voice, then turns text into video.
Everything runs on this computer.

## When someone asks you to set it up or run it

1. `.venv/bin/python -m second_take check --computer` if `.venv` exists, else look at the chip and memory yourself
   (`sysctl -n machdep.cpu.brand_string hw.memsize`). Apple silicon with 16 GB or more is the tested ground. Say clearly that
   NVIDIA and Linux are untested.
2. `./scripts/setup.sh`. It may install ffmpeg, whisper-cpp and uv with Homebrew and then **asks** before it downloads 4.3 GB of
   models. Tell the person the size and get their yes; only then you may use `./scripts/setup.sh --yes`.
3. `./start --quiet` in the background, then tell them to open `http://localhost:4310`.
4. Let the person do the consent step themselves. Never tick it, script it or work around it.

Problems: `.venv/bin/python -m second_take check` names what is missing. Each job writes `data/logs/<job>.log`.
Port taken: `SECOND_TAKE_PORT=4311 ./start`.

## Rules that are never relaxed

- A folder that was trained elsewhere is linked and only read. Never write, move or delete through those links.
- No consent, no training. Every exported video goes through `engine/label.py`; do not add a switch for it.
- The service listens on 127.0.0.1 only and refuses other hosts and origins (`api.only_this_computer`).
- A face, a voice or a trained model never enters git or a test. The only exception is `docs/images/`: pictures of the owner, which he
  chose to publish. Never add anyone else there. Tests draw their own films.
- No new dependency or model without a licence check in `THIRD_PARTY_NOTICES.md`. Nothing under GPL or AGPL.

## Where things are

| Path | What |
|---|---|
| `second_take/api.py` | HTTP service, also hands out the finished screens from `second_take/screens/` |
| `second_take/jobs.py` | One heavy job at a time, as its own process. Stop sends Ctrl-C to the job, which saves first |
| `second_take/engine/run.py` | Entry of a job. Prints `@@{json}` lines: `stages`, `stage` + `done` + `left`, `note`, `result`, `error` |
| `second_take/engine/train.py` | One look: clips → voice → motion → face → test. Finished parts are kept |
| `second_take/engine/person.py` | The voice all looks share, which look's mouth models speak, and faces or voices linked from another folder |
| `second_take/engine/make.py` | `run`: voice → movement → cutout → polish → lips → check → label (Full HD). `bigger`: sharpen → label (4K), only when asked |
| `second_take/engine/plan.py` | Stages and time estimates; learns this computer's speed in `data/speeds.json` |
| `second_take/engine/face/` | Adapted MIT code: tracking, training, drawing. Keep the first line of each file |
| `second_take/models.py` | Every model: source, licence, checksum, download |
| `web/` | Next.js screens, exported as plain files. `lib/api.ts` has the types of the service |
| `data/`, `models/`, `config.toml` | Private or big. Git ignores them |

## Changing things

- `ValueError` messages in the engine are shown to the person. Write them as plain advice: what is wrong, what to do.
- A step that leaves a file checks for it first and writes to a `.part` name, so stop and go on always works.
- After a change in `web/`: `./scripts/build-web.sh`, and commit `second_take/screens/` with it.
- Text in the app: short, plain English. One question per screen. Every visible thing does something real.
- Checks: `.venv/bin/python -m unittest`, and `cd web && pnpm exec tsc --noEmit`. Training changes need one real run.
- Heavy work uses the graphics chip for minutes to hours. Ask before you start a training, and never stop a process you did not start.
