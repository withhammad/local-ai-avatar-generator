# Design

**World.** The broadcast monitor. Before a programme goes out, a studio checks its screen with six colour bars. Here each of
the six steps owns one bar. A bar is dark until its step is done; when all six are lit, you are ready to go on air.

**Scene.** Someone at a desk, day or evening, half curious and half careful about giving a computer their face. Light and dark
follow the system.

**Structure.** Two parts on every step: the *monitor* (left, always shows the real thing: your clip, the training picture, your
script, your video) and the *question* (right, one at a time). Under the monitor: the six bars, which are also the way back to a step.

**Colour.** Neutral black, white and grey. Colour belongs to the bars and to states, nothing else. Main button is ink on paper,
paper on ink in the dark.

| Bar | Step | Light and dark |
|---|---|---|
| yellow | Agree | `oklch(0.84 0.165 90)` |
| cyan | Videos | `oklch(0.76 0.115 210)` |
| green | Voice | `oklch(0.70 0.160 148)` |
| magenta | Train | `oklch(0.64 0.220 345)` |
| red | Script | `oklch(0.62 0.215 27)` |
| blue | Video | `oklch(0.53 0.215 264)` |

**Type.** Geist for everything. Geist Pixel only for what a camera writes on its own screen: time, counters, percent.
Scale: 13, 15, 17, 22, 32 px. Headings 600, tracking -0.02em.

**Shape.** The monitor has 14 px corners; controls 10 px; bars are square. Lines instead of shadows; the monitor alone is raised.

**Motion.** 100 to 300 ms, `cubic-bezier(0.23, 1, 0.32, 1)`. The one authored moment: a bar lights up from the bottom when its
step is done. Reduced motion keeps the fade and drops the movement.
