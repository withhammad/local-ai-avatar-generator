# Plan

**Goal.** A person opens the app on their own computer, adds their own videos and voice, trains an avatar, types a
script and gets a talking video of themselves. Nothing leaves the computer.

## The method, in six steps

1. **Agree.** The person confirms that the face and voice are theirs, or that they have permission. Without it nothing trains.
2. **Videos.** Every file is checked for length, sound, light range, and how big and how visible the face is.
3. **Voice.** Taken from the same videos, or from a separate recording.
4. **Train.** Two small models: sound to mouth shape, and mouth shape to picture. With enough speech the voice model is tuned too.
5. **Script.** Typed text, spoken several times; the take with the right words wins.
6. **Video.** Real movement is chosen from the person's own clips for every sentence. Only mouth, moustache and chin are
   drawn new. Words, lips and joins are checked and an AI label is added. The video is Full HD; 4K is made after the person says yes.

## One person, several looks

An avatar is one person with one voice. A look is one set of clothes in one room, with its own videos and its own trained face.
The mouth shapes come from the look that learned from the most video, so a new look with one minute of film still speaks well.
A look or a voice can also be linked from a folder that was trained before; the app reads it there and changes nothing.

## Parts

| Part | Job |
|---|---|
| `web/` | The screens (Next.js, exported to plain files, served by the service) |
| `second_take/api.py` | The local service on `127.0.0.1`, nothing else can reach it |
| `second_take/jobs.py` | One heavy job at a time, with progress, stop and resume |
| `second_take/engine/` | The real work, run as a separate process per job |
| `data/`, `models/` | The person's files and the downloaded models. Git ignores both |
