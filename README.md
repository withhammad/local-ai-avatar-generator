<div align="center">

<img src="web/app/icon.svg" width="72" alt="Second Take logo">

# Second Take

### Local AI avatar generator for Mac. Type a script, get a talking video of yourself.

Your own trained voice · lip sync · automatic checks · 4K · nothing leaves your computer

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-2ea44f)](LICENSE)
[![Mac with Apple silicon](https://img.shields.io/badge/Mac-Apple%20silicon-131417?logo=apple)](#quick-start)
[![Python 3.11 and 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch on the Apple graphics chip](https://img.shields.io/badge/PyTorch-MPS-EE4C2C?logo=pytorch&logoColor=white)](#how-it-works-inside)
[![Stars](https://img.shields.io/github/stars/withhammad/local-ai-avatar-generator?style=social)](https://github.com/withhammad/local-ai-avatar-generator/stargazers)

[Quick start](#quick-start) · [Screenshots](#screenshots) · [How it works](#how-it-works-inside) · [Measured results](#measured-not-promised) · [Questions](#questions)

<img src="docs/images/talking-ai-avatar-demo.gif" width="320" alt="Talking AI avatar of Hammad Yousuf, made on a Mac: he speaks to the camera and points with one finger">

*This is an AI video. I did not say this to a camera: I typed it.*

</div>

![Five looks of the same AI avatar with one trained voice: white shirt, black shirt, navy t-shirt, olive jacket, black shirt with a neon sign](docs/images/local-ai-avatar-generator-five-looks.png)

The person in these pictures is me, [Hammad Yousuf](https://github.com/withhammad). The videos were made on my Mac with the method
that became this app. I trained it on existing clips of my digital avatar; you can use normal phone videos.

## Why

- 🔒 **Private.** No account, no upload, no subscription. Your face and your voice stay on your Mac.
- 🎙️ **Your voice.** It trains on your own recordings, and it listens back to every sentence to check each word.
- 👄 **Only the mouth is drawn.** Eyes, head, hands and clothes come from your own video, so you still look like yourself.
- 👕 **Many looks, one voice.** A white shirt, a suit, another room: film it once and choose it for every script.
- ✅ **It checks itself.** Words, lips and every change of movement are measured before you see "it is good".
- 🏷️ **Honest.** Nothing trains without consent, and every video says "Made with AI".

## Quick start

You need a Mac with Apple silicon (M1 or newer), at least 16 GB of memory and about 25 GB of free space.

```bash
git clone https://github.com/withhammad/local-ai-avatar-generator.git
cd local-ai-avatar-generator
bash scripts/setup.sh
bash start
```

`setup.sh` looks at your computer first, installs what is missing into this folder, and asks before it downloads the public
models (4.3 GB, from their authors' own pages). `start` opens the app in your browser at `http://localhost:4310`.

Using an AI coding tool? Open this folder in it and say *"read AGENTS.md, set this up and start it"*.

## Screenshots

| Write what you want to say | It checks the finished video |
|---|---|
| ![Script page of the local AI avatar generator](docs/images/ai-avatar-script-to-video.png) | ![Finished AI avatar video with the checks for words, lips and movement](docs/images/ai-avatar-video-quality-check.png) |
| **Choose how long it trains** | **See every model it uses** |
| ![Training choices: quick, good or best](docs/images/ai-avatar-training-choice.png) | ![Models and computer check, all on this Mac](docs/images/ai-avatar-models-on-this-mac.png) |

![Choosing a look for the AI avatar: white shirt, navy, olive](docs/images/ai-avatar-looks.png)

## Six steps

| Step | What you do | What happens |
|---|---|---|
| 1. Agree | Confirm that the face and voice are yours, or that the person said yes | Nothing can be trained without it |
| 2. Videos | Drop videos in, or film yourself in the app with a text to read | Every file is checked: face, size, light, sound |
| 3. Voice | Use the voice from the videos, or record it separately | With 4 minutes of speech the voice is trained, with less it is copied from a sample |
| 4. Train | Choose quick, good or best | Real progress, time left, and a picture of what it has learned so far. Stop and go on whenever you like |
| 5. Script | Type what you want to say, choose the clothes and the shape | You see how long the video will be and how long making it takes |
| 6. Video | Watch it in Full HD. Good? Then the app makes the 4K version. Not good? Ask for another take | Every word, the lips and every change of movement are checked |

## How it works inside

The app does not invent a new person from one photo. It uses your **real footage** and only draws what has to change.

```mermaid
flowchart LR
  S[Script] --> V[Voice<br>several takes, the one with<br>the right words wins]
  V --> M[Movement<br>real clips that fit<br>the rhythm of the voice]
  V --> L[Mouth shapes<br>from the sound]
  M --> D[Drawing<br>only mouth, moustache, chin]
  L --> D
  D --> C[Check<br>words, lips, movement]
  C --> A[AI label, Full HD]
  A -->|you say it is good| K[4K]
```

- **Movement** is chosen by dynamic programming over all pictures of your clips: long, uninterrupted stretches whose loudness
  matches the new voice, joined where your body is in nearly the same place, in a pause or with a new sentence. Nothing is shown
  twice while there is other footage, the last three videos are avoided, and the video ends with quiet hands.
- **Mouth** uses three small recurrent networks (sound to shape) and a U-Net (shape to picture), both trained only on you. Cheeks
  and beard stay real and are moved gently along with the new jaw.
- **Voice** is [Chatterbox](https://huggingface.co/ResembleAI/chatterbox), tuned with a small LoRA. Whisper listens back to every take.
- **The room stands still** while your head moves a little less: Apple's Vision framework cuts you out, on your Mac.
- **Check.** Whisper listens to the whole finished video. The mouth in the finished picture is measured again and compared with
  what the voice asked for; SyncNet is an optional second opinion. At every change of movement the body before and after is
  compared, and the app shows you the places so you can look yourself.

## Measured, not promised

Two short videos, made from start to finish through the app on a Mac with an M5 Pro chip and 48 GB. The two looks were trained
before on the same computer (30,000 steps, 6.7 and 4 minutes of film) and linked.

| | Filmed upright, 5.6 s | Filmed wide, shown upright, 3.9 s |
|---|---|---|
| Words that Whisper heard right | 18 of 18 | 11 of 11 |
| Mouth in the picture follows the voice | 97% | 99% |
| SyncNet, a judge that does not know this app | 8.3, one picture (0.04 s) early | 7.4, one picture (0.04 s) early |
| Visible changes of movement | 0 of 2 | 0 of 1 |
| Time to make it, **processor only** | about 4½ min | about 5 min |

Higher is better for SyncNet; it gave the original, unchanged clips of the same person 7.5 to 11.

**Not measured yet:** a complete new training and the 4K step on the graphics chip. The times the app shows for them come from
single parts that were timed on this Mac. After the first run the app uses the times of your own computer.

## Your face is yours

- The app answers only to the browser on your own computer. It has no account, no statistics and no upload.
- It goes online for one thing: downloading a model when you ask for it.
- Every finished video says **Made with AI** in the picture and inside the file. There is no switch for it.
- Your files are in one folder, `data/`. Git ignores it. Deleting an avatar deletes everything that was made from it.

Use it for yourself, or for someone who agreed. Copying a person without their consent is wrong, and in many countries it is
against the law.

## What it cannot do yet

- **English scripts only.** Other languages need another voice and word check.
- **NVIDIA cards and Linux are not tested.** The code chooses the card by itself, but nobody has run it there. Without macOS the
  room moves a little with the head, because the cut-out uses Apple Vision.
- It cannot put you in clothes or rooms that are not in your videos.
- Hands move as in your clips, in the rhythm of the voice. The app does not understand what a gesture means.
- Beards, hands in front of the mouth and strong side views are the hard cases.

## Questions

**Can I make an AI avatar of myself on my own computer, without a cloud service?** Yes, that is what this is for. You need a Mac
with Apple silicon and a few minutes of video of yourself.

**Does it clone my voice?** It trains a voice on your own recordings, on your Mac, after you confirm that the voice is yours or
that the person agreed.

**How good is the lip sync?** Look at the demo and at the measured numbers above. Lip sync is the part I still improve most.

**Is it free?** The code is free under the MIT licence. It downloads public models that keep their own licences.

## Who made this

I am [Hammad Yousuf](https://www.linkedin.com/in/withhammad), an AI engineer in Dubai. I designed the system, trained the voice and
the face models, set the quality targets and tested every result. I built it with Claude Code as my coding tool. Everything runs on
my own Mac, not on a server.

It is an early version. Questions and ideas are welcome in the
[issues](https://github.com/withhammad/local-ai-avatar-generator/issues). If it helps you, a ⭐ helps other people find it.

## Commands

```bash
bash start                                    # start the app (Ctrl-C saves running work, then stops)
.venv/bin/python -m second_take check         # is this computer ready?
.venv/bin/python -m second_take models        # download missing models, asks first
.venv/bin/python -m unittest                  # tests, without real people and without a graphics chip
bash scripts/build-web.sh                     # rebuild the screens after a change in web/ (needs Node and pnpm)
```

Models, data or trained avatars in another folder, or work on the processor only while another program needs the graphics
chip: copy `config.example.toml` to `config.toml`.

## Credits

The face training and drawing is adapted from the MIT-licensed talking-head code by **sanskarprajapati**. The voice model is
Chatterbox by **Resemble AI**; listening is Whisper by **OpenAI** and whisper.cpp; face tracking is **Google MediaPipe**; 4K is
Real-ESRGAN by **Xintao Wang**; the optional lip judge is SyncNet by **Joon Son Chung and Andrew Zisserman**.
Every source, licence and limit is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence

MIT for the code in this repository. The models keep their own licences.
