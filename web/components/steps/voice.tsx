"use client";

import { Mic, Square } from "lucide-react";
import { useState } from "react";
import { Monitor, Question } from "@/components/monitor";
import { Progress, working } from "@/components/progress";
import { Answer, Button, Note } from "@/components/ui";
import { patch, post, type AvatarFull } from "@/lib/api";
import { clock } from "@/lib/format";
import { useLive } from "@/lib/live";
import type { Recorder } from "@/lib/record";
import { ClipRow, Drop, SendingRow, useSending } from "./videos";

/** Something easy to read aloud, with many different sounds and a few questions, so the voice has some life in it. */
export const READ = [
  "Good morning! I have a few small stories for you, so sit down for a minute.",
  "Last week I walked along the river before sunrise. The air was cold, the birds were loud, and a fisherman waved at me from a yellow boat. Have you ever been up that early? It feels like the whole town belongs to you.",
  "On the way back I bought bread, six oranges and a jar of honey. The woman in the shop asked me why I was smiling. I said, honestly, I don't know!",
  "Then the phone rang. My brother wanted to know if Thursday at half past three would be good for a visit. Of course it would. We talked about music, about his new job, and about a very large dog that had jumped into his car.",
  "Some days are like that. Nothing big happens, and still you remember them for years. So here is my advice: leave the house ten minutes earlier than you need to, look around, and say hello to somebody.",
  "That's all. Thank you for listening, and see you next time.",
];

/** One voice for the person, whatever the clothes. */
export function Voice({ avatar, recorder, sending, next, onNext }: {
  avatar: AvatarFull; recorder: Recorder; sending: ReturnType<typeof useSending>; next: string; onNext: () => void;
}) {
  const { refresh } = useLive();
  const [error, setError] = useState<string | null>(null), [changing, setChanging] = useState(false), [busy, setBusy] = useState(false);
  const recording = avatar.voice_mode === "recording", clips = avatar.recordings, { voice, voice_job: job } = avatar;
  const act = async (what: () => Promise<unknown>) => {
    setError(null);
    setBusy(true);
    try { await what(); await refresh(); return true; } catch (e) { setError((e as Error).message); return false; } finally { setBusy(false); }
  };
  const pick = (mode: "videos" | "recording") => act(() => patch(`avatars/${avatar.id}`, { voice_mode: mode }));

  if (job && job.state !== "done") return (
    <Question title={working(job) ? "Your voice is being learned" : job.state === "failed" ? "The voice stopped" : "The voice is paused"} id="learning">
      <Progress job={job} color="bg-bar-3" stopped="Your progress is saved. Go on whenever you like." />
    </Question>
  );
  const training = avatar.looks.some((l) => working(l.job));
  if (voice.ready && !changing) return (
    <Question title="The voice is ready" id="voice-ready">
      <p className="text-soft">{voice.linked ? "It was trained before, in another folder." : voice.kind === "trained" ? `Trained from ${voice.minutes} minutes of speech.` : "Copied from a short sample. With 4 minutes of speech or more it can be trained and sounds closer."}
        {avatar.looks.length > 1 && " All looks share it."}</p>
      <audio controls preload="none" src={`/api/avatars/${avatar.id}/voice?at=${job?.ended ?? 0}`} className="h-11 w-full" />
      <div className="flex flex-wrap gap-2">
        <Button onClick={onNext}>{next}</Button>
        <Button look="quiet" disabled={training} onClick={() => setChanging(true)}>Change the voice</Button>
      </div>
    </Question>
  );
  const learn = async () => { if (await act(() => post(`avatars/${avatar.id}/voice/learn`))) setChanging(false); };
  return (
    <Question title={voice.ready ? "Which voice instead?" : "Which voice should it have?"} id="voice">
      <div role="radiogroup" aria-label="Which voice should it have?" className="space-y-2.5">
        <Answer name="voice" value="videos" checked={avatar.voice_mode === "videos"} onPick={() => pick("videos")} title="The voice in the videos" text="Nothing more to do. Good when the sound is clear." />
        <Answer name="voice" value="recording" checked={recording} onPick={() => pick("recording")} title="A separate recording" text="Better when the videos have noise, echo or music." />
      </div>
      {recording && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            {recorder.on
              ? <Button onClick={recorder.close}><Square aria-hidden className="fill-current" />Finish, {clock(recorder.seconds)}</Button>
              : <Button look={clips.length ? "plain" : "main"} onClick={async () => { await recorder.open(); recorder.start(); }}><Mic aria-hidden />Record now</Button>}
            {!recorder.on && <span className="text-soft">Read the text on the screen aloud, or say anything you like.</span>}
          </div>
          {recorder.error && <Note state="bad">{recorder.error}</Note>}
          {!recorder.on && <Drop accept="audio/*,.wav,.mp3,.m4a,.aac,.flac,.ogg" onFiles={sending.send} big={false} label="Add a sound file" />}
        </div>
      )}
      {recording && (clips.length > 0 || sending.sending.length > 0) && (
        <ul className="divide-y divide-line border-y border-line">
          {clips.map((c) => <ClipRow key={c.id} clip={c} locked={false} chosen={false} onChoose={() => {}} />)}
          {sending.sending.map((s) => <SendingRow key={s.key} sending={s} onForget={() => sending.forget(s.key)} />)}
        </ul>
      )}
      {avatar.voice_mode !== "linked" && (
        <div aria-live="polite">
          {!avatar.speech_enough ? <p className="text-soft">{avatar.checking ? "Checking the sound…" : "At least 10 seconds of speech are needed."}</p>
            : avatar.speech_trains ? <Note state="good"><span className="tabular-nums">{clock(avatar.speech)}</span> of speech. Enough to train the voice, which sounds most like the person.</Note>
            : <Note state="warn"><span className="tabular-nums">{clock(avatar.speech)}</span> of speech. The voice will be copied from a short sample. With 4 minutes or more it is trained and sounds closer.</Note>}
        </div>
      )}
      {error && <Note state="bad">{error}</Note>}
      <div className="flex flex-wrap gap-2">
        {voice.ready ? <>
          <Button busy={busy} disabled={!avatar.speech_enough || avatar.checking || recorder.on || avatar.voice_mode === "linked"} onClick={learn}>Learn this voice</Button>
          <Button look="quiet" onClick={() => setChanging(false)}>Keep the old one</Button>
        </> : <Button disabled={!avatar.speech_enough || avatar.checking || recorder.on} onClick={onNext}>Continue</Button>}
      </div>
    </Question>
  );
}

export function VoiceMonitor({ avatar, recorder }: { avatar: AvatarFull; recorder: Recorder }) {
  const clip = avatar.looks.flatMap((l) => l.clips).find((c) => c.poster);
  if (avatar.voice_mode === "recording" && (!avatar.voice.ready || recorder.on || recorder.ready)) return (
    <Monitor done={2} label="Text to read aloud" left={recorder.on ? "● Rec" : "Read this aloud"} right={recorder.on ? clock(recorder.seconds) : null}
      bottom={recorder.on ? <Level value={recorder.level} /> : null}>
      <div tabIndex={0} className="absolute inset-0 overflow-y-auto px-6 pb-20 pt-16 sm:px-12 sm:pt-20">
        <div className="mx-auto max-w-[46ch] space-y-5 text-lg leading-snug sm:text-[1.6rem] sm:leading-[1.4]">{READ.map((p) => <p key={p}>{p}</p>)}</div>
      </div>
    </Monitor>
  );
  if (!clip) return <Monitor done={2} label="The voice">{avatar.poster && <img src={avatar.poster} alt="" className="absolute inset-0 size-full object-contain" />}</Monitor>;
  return (
    <Monitor done={2} label="One of your videos" left="Listen to the sound" right={clip?.report ? clock(clip.report.seconds) : null}>
      <video src={`/api/clips/${clip.id}/file`} poster={clip.poster ?? undefined} controls playsInline preload="metadata" className="absolute inset-0 size-full object-contain" />
    </Monitor>
  );
}

/** How loud the microphone is right now. Too quiet and too loud are easy to see. */
export function Level({ value }: { value: number }) {
  const bars = 28, lit = Math.round(value * bars);
  return (
    <div className="flex items-center gap-3">
      <div aria-hidden className="flex h-5 flex-1 gap-[3px]">
        {Array.from({ length: bars }, (_, i) => <span key={i} className={`flex-1 ${i < lit ? (i > 24 ? "bg-bar-5" : i > 20 ? "bg-bar-1" : "bg-bar-3") : "bg-white/15"}`} />)}
      </div>
      <span className="sr-only">Recording</span>
    </div>
  );
}
