"use client";

import { Square, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Monitor, Question, ScreenText } from "@/components/monitor";
import { Button, cn, Mark, Note } from "@/components/ui";
import { clock } from "@/lib/format";
import type { Recorder } from "@/lib/record";
import { Level, READ } from "./voice";

export type Tip = { good: boolean; text: string } | null;

/** Looks at one picture a second while the camera is open, and says what would make the video better. */
export function useCoach(camera: Recorder): Tip {
  const [tip, setTip] = useState<Tip>(null);
  const stream = camera.stream;
  useEffect(() => {
    if (!stream) { setTip(null); return; }
    const video = document.createElement("video"), canvas = document.createElement("canvas");
    let open = true;
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    void video.play().catch(() => {});
    const look = async () => {
      if (video.videoWidth) {
        const width = Math.min(640, video.videoWidth);
        canvas.width = width;
        canvas.height = Math.round((video.videoHeight * width) / video.videoWidth);
        canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height);
        const picture = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.85));
        try {
          const answer = picture && await fetch(`/api/glance?scale=${(video.videoWidth / width).toFixed(3)}`, { method: "POST", body: picture, headers: { "Content-Type": "image/jpeg" } });
          if (open && answer && answer.ok) setTip(await answer.json());
        } catch { /* the page already says so when the app is not running */ }
      }
      if (open) timer = setTimeout(look, 1000);
    };
    let timer = setTimeout(look, 400);
    return () => { open = false; clearTimeout(timer); video.srcObject = null; };
  }, [stream]);
  return tip;
}

export function Filming({ camera, tip }: { camera: Recorder; tip: Tip }) {
  return (
    <Question title={camera.on ? "You are on" : "Look into the camera"} id={camera.on ? "on" : "before"}>
      <p className="text-soft">{camera.on ? "Read the text, or just talk. A mistake does not matter: say it again and go on." : "The text on the screen is there to read aloud. Two minutes or more is best, in one or more goes."}</p>
      <div aria-live="polite" className="min-h-6">
        {tip ? <Note state={tip.good ? "good" : "warn"}>{tip.text}</Note> : <p className="text-soft">Looking at the picture…</p>}
      </div>
      {camera.on && camera.seconds > 0 && <p className="text-soft">{camera.seconds < 20 ? "Keep going…" : camera.seconds < 120 ? "Good. More makes the avatar better." : "That is plenty. Finish whenever you like."}</p>}
      <div className="flex flex-wrap gap-2">
        {camera.on
          ? <Button disabled={camera.seconds < 5} onClick={camera.close}><Square aria-hidden className="fill-current" />Finish, <span className="tabular-nums">{clock(camera.seconds)}</span></Button>
          : <Button onClick={camera.start}><span aria-hidden className="size-3 rounded-full bg-bar-5" />Start filming</Button>}
        {!camera.on && <Button look="quiet" onClick={camera.close}><X aria-hidden />Cancel</Button>}
      </div>
    </Question>
  );
}

/** The live picture as in a mirror. The text stands at the top, close to the camera, so the eyes stay near it. */
export function CameraMonitor({ camera, tip }: { camera: Recorder; tip: Tip }) {
  const video = useRef<HTMLVideoElement>(null), text = useRef<HTMLDivElement>(null);
  useEffect(() => { if (video.current) video.current.srcObject = camera.stream; }, [camera.stream]);
  // about 2.5 words a second; anyone can scroll by hand as well
  useEffect(() => {
    if (!camera.on) return;
    const box = text.current;
    if (!box) return;
    const words = READ.join(" ").split(" ").length, speed = (box.scrollHeight - box.clientHeight) / (words / 2.5);
    let place = box.scrollTop, last = performance.now();
    const tick = setInterval(() => {
      const now = performance.now();
      if (Math.abs(box.scrollTop - place) > 3) place = box.scrollTop;
      place += (speed * (now - last)) / 1000;
      last = now;
      box.scrollTop = place;
    }, 40);
    return () => clearInterval(tick);
  }, [camera.on]);
  return (
    <Monitor done={1} label="Your camera" bottom={
      <div className="space-y-3">
        <div className="flex items-end justify-between gap-4">
          <ScreenText className={camera.on ? "bg-bar-5 text-black" : undefined}>{camera.on ? "Rec" : "Ready"}</ScreenText>
          {camera.on && <ScreenText>{clock(camera.seconds)}</ScreenText>}
        </div>
        <Level value={camera.level} />
      </div>
    }>
      <div className="absolute inset-x-0 bottom-0 top-[32%]">
        <video ref={video} autoPlay muted playsInline className="absolute inset-0 size-full -scale-x-100 object-cover" />
        <Corners good={tip?.good ?? false} />
      </div>
      <div ref={text} tabIndex={0} aria-label="Text to read" className="absolute inset-x-0 top-0 h-[32%] overflow-y-auto px-6 py-4 sm:px-10">
        <div className="mx-auto max-w-[44ch] space-y-3 text-center text-base leading-snug sm:text-lg">{READ.map((p) => <p key={p}>{p}</p>)}</div>
      </div>
    </Monitor>
  );
}

const Corners = ({ good }: { good: boolean }) => (
  <div aria-hidden className={cn("pointer-events-none absolute left-1/2 top-[8%] aspect-[3/4] h-[62%] -translate-x-1/2 transition-colors", good ? "text-bar-3" : "text-white/70")}>
    {["left-0 top-0 border-l-2 border-t-2", "right-0 top-0 border-r-2 border-t-2", "bottom-0 left-0 border-b-2 border-l-2", "bottom-0 right-0 border-b-2 border-r-2"].map((c) => (
      <span key={c} className={cn("absolute size-7 !border-current", c)} />
    ))}
  </div>
);

/** One drawn person, so the examples need nobody's face. */
function Sitter({ x = 400, y = 0, size = 1, turn = 0, light = 1 }: { x?: number; y?: number; size?: number; turn?: number; light?: number }) {
  const tone = (l: number) => `oklch(${(l * light).toFixed(3)} 0 0)`;
  return (
    <g transform={`translate(${x} ${300 + y}) scale(${size}) translate(-400 -300)`}>
      <path d="M190 620c10-118 74-168 158-184 16-3 22-14 22-30v-26h60v26c0 16 6 27 22 30 84 16 148 66 158 184v300H190z" fill={tone(0.44)} />
      <path d="M400 128c62 0 98 46 98 112 0 84-44 158-98 158s-98-74-98-158c0-66 36-112 98-112z" fill={tone(0.58)} />
      <path d={`M${400 + turn * 62} 232v50l${turn < 0 ? -16 : 16} 8`} fill="none" stroke={tone(0.4)} strokeWidth="7" strokeLinecap="round" strokeLinejoin="round" />
      <path d={`M${370 + turn * 52} 338q${30} 12 ${60} 0`} fill="none" stroke={tone(0.4)} strokeWidth="7" strokeLinecap="round" />
    </g>
  );
}

export function Guide() {
  return (
    <svg viewBox="0 0 800 600" className="absolute inset-0 size-full" preserveAspectRatio="xMidYMid slice" role="img" aria-label="A head and shoulders in the middle of the picture">
      <rect width="800" height="600" fill="oklch(0.285 0 0)" />
      <Sitter />
      <g fill="none" stroke="white" strokeWidth="2.5">
        <path d="M280 150v-44h44M520 150v-44h-44M280 380v44h44M520 380v44h-44" />
        <path d="M262 226h276" strokeDasharray="2 8" strokeLinecap="round" opacity=".75" />
      </g>
    </svg>
  );
}

const EXAMPLES = [
  { good: true, title: "Close, looking at you", picture: <Sitter /> },
  { good: false, title: "Too far away", picture: <Sitter size={0.42} y={95} /> },
  { good: false, title: "Turned away", picture: <Sitter x={470} turn={1} /> },
  { good: false, title: "Too dark", picture: <Sitter light={0.62} /> },
];

/** What works and what does not, before anyone films anything. */
export function Examples() {
  return (
    <div className="space-y-4">
      <ul className="grid grid-cols-4 gap-2">
        {EXAMPLES.map((e) => (
          <li key={e.title}>
            <svg viewBox="100 60 600 540" className="block w-full rounded-[8px]" aria-hidden><rect x="100" y="60" width="600" height="540" fill={e.title === "Too dark" ? "oklch(0.17 0 0)" : "oklch(0.285 0 0)"} />{e.picture}</svg>
            <p className="mt-1.5 flex gap-1.5 text-xs text-soft"><Mark state={e.good ? "good" : "bad"} className="mt-px size-3.5" /><span><span className="sr-only">{e.good ? "Good: " : "Avoid: "}</span>{e.title}</span></p>
          </li>
        ))}
      </ul>
      <p className="text-soft">Same place, same light and same clothes in every video. A quiet room, no music. Two to five minutes together is good.</p>
    </div>
  );
}
