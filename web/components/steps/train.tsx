"use client";

import { ArrowRight } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { Monitor, Question } from "@/components/monitor";
import { onScreen, Progress, working } from "@/components/progress";
import { Answer, Button, Note } from "@/components/ui";
import { post, type AvatarFull, type LookFull, type Quality } from "@/lib/api";
import { about } from "@/lib/format";
import { useLive } from "@/lib/live";

const CHOICES: { id: Quality; title: string; text: string }[] = [
  { id: "quick", title: "Quick look", text: "See if your videos work well. The mouth stays a little soft." },
  { id: "good", title: "Good", text: "The right choice for most people." },
  { id: "best", title: "Best", text: "The sharpest teeth and skin. Start it when you go out." },
];
const ORDER: Quality[] = ["quick", "good", "best"];

export function Train({ avatar, look, onNext }: { avatar: AvatarFull; look: LookFull; onNext: () => void }) {
  const { state, refresh } = useLive();
  const trained = look.trained.steps ?? 0, job = look.job, { voice } = avatar;
  const more = look.linked ? [] : ORDER.filter((q) => look.steps[q] > trained);
  const [quality, setQuality] = useState<Quality>(trained ? (more[0] ?? "best") : "good");
  const [again, setAgain] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const missing = (state?.models_missing.length ?? 0) > 0;
  const start = async () => {
    setBusy(true);
    setError(null);
    try { await post(`looks/${look.id}/train`, { quality }); await refresh(); setAgain(false); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };

  if (job && job.state !== "done") return (
    <Question title={working(job) ? look.linked ? "Trying your trained avatar" : "Your avatar is learning" : job.state === "failed" ? "The training stopped" : "The training is paused"} id="training">
      <Progress job={job} color="bg-bar-4" stopped="Your progress is saved. Go on whenever you like." />
      {trained > 0 && <Button look="plain" onClick={onNext}>Write a script meanwhile<ArrowRight aria-hidden /></Button>}
    </Question>
  );
  if (trained && !again) return (
    <Question title={avatar.looks.length > 1 ? `“${look.name}” is ready` : "Your avatar is ready"} id="trained">
      <p className="text-soft">On the screen: a part of the video that it never saw in training, with the mouth drawn by your avatar.</p>
      <dl className="divide-y divide-line border-y border-line">
        {look.trained.lips != null && <Row name="Lips follow the sound" value={`${Math.round(look.trained.lips * 100)}%`} />}
        <Row name="Voice" value={!voice.ready ? "None yet" : voice.kind === "trained" ? "Trained" : "Copied from a sample"} />
        <Row name="Learned from" value={`${look.trained.minutes ?? 0} min of video`} />
        <Row name="Training steps" value={trained.toLocaleString("en")} />
      </dl>
      {voice.ready && (
        <div>
          <p className="font-medium">Hear the voice</p>
          <audio controls preload="none" src={`/api/avatars/${avatar.id}/voice`} className="mt-2 h-11 w-full" />
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        <Button onClick={onNext}>Write a script<ArrowRight aria-hidden /></Button>
        {more.length > 0 && <Button look="quiet" onClick={() => setAgain(true)}>Train it more</Button>}
      </div>
    </Question>
  );
  return (
    <Question title={trained ? "How much more?" : "How good should it be?"} id="quality">
      <p className="text-soft">{trained ? "It goes on from where it stopped. Nothing is lost." : "Longer training gives a clearer mouth. You can stop at any time and go on later."}</p>
      <div role="radiogroup" aria-label="How good should it be?" className="space-y-2.5">
        {CHOICES.filter((c) => !trained || more.includes(c.id)).map((c) => (
          <Answer key={c.id} name="quality" value={c.id} checked={quality === c.id} onPick={() => setQuality(c.id)} title={c.title} text={c.text} aside={about(look.estimates[c.id])} />
        ))}
      </div>
      <p className="text-soft">{look.estimate_known ? "Times are from earlier training on this computer." : "Times were measured on a Mac with an M5 Pro chip. After a few minutes of training you see the time for this computer."}</p>
      {missing && <Note state="warn">Some parts are not here yet. <Link href="/computer" className="underline">Get them first</Link>.</Note>}
      {error && <Note state="bad">{error}</Note>}
      <div className="flex gap-2">
        <Button busy={busy} disabled={missing} onClick={start}>{trained ? "Go on training" : "Start training"}</Button>
        {again && <Button look="quiet" onClick={() => setAgain(false)}>Back</Button>}
      </div>
    </Question>
  );
}

const Row = ({ name, value }: { name: string; value: string }) => (
  <div className="flex justify-between gap-4 py-2.5"><dt className="text-soft">{name}</dt><dd className="text-right font-medium tabular-nums">{value}</dd></div>
);

export function TrainMonitor({ look, done }: { look: LookFull; done: number }) {
  const job = look.job, trained = !!look.trained.steps, active = job && job.state !== "done";
  const [broken, setBroken] = useState<string | null>(null);
  const face = job?.stages.find((s) => s.id === "face"), drawing = active && (face?.done ?? 0) > 0;
  // a new address for every percent, so the browser asks for the newest picture
  const picture = `/api/looks/${look.id}/preview?at=${Math.floor((face?.done ?? 0) * 100)}`;
  if (trained && !active) return (
    <Monitor done={done} label="Test of your avatar" left="Mouth drawn by your avatar">
      <video src={`/api/looks/${look.id}/test`} controls playsInline preload="metadata" className="absolute inset-0 size-full object-contain" />
    </Monitor>
  );
  return (
    <Monitor done={done} label="Training" left={active ? onScreen(job, job.stages.find((s) => s.id === job.stage)?.title) : null} right={active ? `${Math.floor(job.progress * 100)}%` : null}
      bottom={drawing && broken !== picture ? <p className="w-fit rounded-[4px] bg-black/70 px-2 py-1 text-xs">Top: your real face. Below: drawn by the avatar, so far.</p> : null}>
      {drawing && broken !== picture
        ? <img src={picture} alt="Real pictures above, pictures drawn by the avatar below" onError={() => setBroken(picture)} className="absolute inset-0 size-full object-contain" />
        : look.poster && active ? <img src={look.poster} alt="" className="absolute inset-0 size-full object-contain opacity-50" /> : undefined}
    </Monitor>
  );
}
