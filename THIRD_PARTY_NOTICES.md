# Third-party code and models

Checked at the original sources on 1 January 2027. This is a working list, not legal advice.
Rules about a person's face and voice apply whatever a software licence says.

## Code that is part of this repository

| What | Author | Licence | Where it is used |
|---|---|---|---|
| Talking-head training and rendering (`second_take/engine/face/`), adapted | sanskarprajapati, [github.com/sanskarprajapati/free-heygen-avatar](https://github.com/sanskarprajapati/free-heygen-avatar), commit `3a5b010` | MIT | Face tracking, lower-face training, drawing the mouth |
| Network layout of the lip-sync judge (`second_take/engine/lipcheck.py`), adapted | Joon Son Chung, [github.com/joonson/syncnet_python](https://github.com/joonson/syncnet_python) | MIT | Optional independent lip score |

The licence texts are at the end of this file. The first project names a company in its title; neither that project nor
this one has any connection to that company, and this program uses no code and no service of that company.

## Models (never included, downloaded from the original author)

| Model | Needed? | Licence | Share | Commercial use | Credit |
|---|---|---|---|---|---|
| [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) voice model, Resemble AI, about 3.2 GB | Yes | MIT | Yes | Yes | Keep the notice |
| [Whisper tiny](https://huggingface.co/openai/whisper-tiny), OpenAI, 151 MB | Yes | MIT at OpenAI, Apache-2.0 on the model page | Yes | Yes | Keep the notice |
| [Whisper large-v3-turbo, q5](https://huggingface.co/ggerganov/whisper.cpp) for whisper.cpp, 574 MB | Yes | MIT | Yes | Yes | Keep the notice |
| [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), Google MediaPipe, 3.8 MB | Yes | Apache-2.0 | Yes | Yes | Keep the notice |
| [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse), Stability AI, 335 MB | Yes, training only | MIT | Yes | Yes | Keep the notice |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) x4plus and its ncnn program, Xintao Wang | Optional, for 4K | BSD-3-Clause (model), MIT (program) | Yes | Yes | Keep the notice |
| [SyncNet weights](https://www.robots.ox.ac.uk/~vgg/software/lipsync/), University of Oxford, 55 MB | Optional, for the independent lip score | The page says "for research purposes under Creative Commons Attribution License" | Link only | **Unclear: treat as research only** | Cite Chung and Zisserman, "Out of time: automated lip sync in the wild", 2016 |

## Programs you install yourself

| Program | Licence | Note |
|---|---|---|
| ffmpeg | LGPL or GPL, depending on the build | Runs as a separate program. Not included |
| whisper.cpp | MIT | Runs as a separate program. Not included |

## Left out on purpose

| What | Why | What is used instead |
|---|---|---|
| RobustVideoMatting (cut-out of the person) | **GPL-3.0**, code and weights. Putting it in this project would put the whole project under the GPL | Apple's Vision framework, which is part of macOS |
| pykakasi, a dependency of Chatterbox for Japanese text | **GPL-3.0-or-later** | Not installed (`override-dependencies` in `pyproject.toml`). English does not need it |
| InfiniteTalk and the Wan video model | Apache-2.0, so allowed, but about 60 GB and not needed by this method | Nothing |

## Python and web packages

All other direct packages are under MIT, BSD, ISC or Apache-2.0: PyTorch, NumPy, SciPy, OpenCV, MediaPipe, Transformers,
Diffusers, Safetensors, librosa, SoundFile, FastAPI, Uvicorn, Next.js, React, Tailwind CSS, Motion, Lucide, NumberFlow,
Sonner. The Geist fonts are under the SIL Open Font License 1.1. `soxr` (used by librosa) is LGPL-2.1, `certifi`, `tqdm` and
`orjson` include MPL-2.0 parts; they are used unchanged as separate packages.

## Licence texts

### Talking-head code

MIT License. Copyright (c) 2026 sanskarprajapati

### SyncNet code

Copyright (c) 2016-present Joon Son Chung.

Both are under these terms:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
