"use client";

import { Pencil, Plus, Trash2 } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";
import { patch, remove, type Avatar, type Look, type State } from "@/lib/api";
import { clock, plural } from "@/lib/format";
import { useLive } from "@/lib/live";
import { Confirm } from "./confirm";
import { working } from "./progress";
import { Button, cn } from "./ui";
import { VideoCard } from "./library";

const WHERE = { videos: "Needs videos", voice: "Needs a voice", training: "Ready to train", ready: "Ready" } as const;

export function status(look: Look): string {
  const job = look.job, trained = !!look.trained.steps;
  if (job?.state === "running") return `${look.linked ? "Trying it" : "Training"}, ${Math.floor(job.progress * 100)}%`;
  if (job?.state === "waiting") return look.linked ? "Waiting to be tried" : "Waiting to train";
  if (job?.state === "failed" && !trained) return "Stopped with a problem";
  if (job?.state === "stopped" && !trained) return look.linked ? "Not tried yet" : "Training paused";
  return look.step === "ready" ? `Ready, ${clock(look.seconds)} of video` : WHERE[look.step];
}

export function Home({ state }: { state: State }) {
  return (
    <div className="mx-auto w-full max-w-[1480px] px-4 pb-16 pt-6 sm:px-6 lg:px-10 lg:pt-10">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-xl">{state.avatars.some((a) => a.ready) ? "What do you want to wear today?" : "Your avatars"}</h1>
        <Button look="plain" asChild><Link href="/?a=new"><Plus aria-hidden />New person</Link></Button>
      </div>
      {state.avatars.map((a) => <Person key={a.id} avatar={a} videos={state.videos.filter((v) => v.avatar === a.id).length} />)}
      {state.videos.length > 0 && (
        <section className="mt-14">
          <div className="flex items-baseline justify-between gap-4">
            <h2 className="text-lg">Newest videos</h2>
            <Link href="/videos" className="rounded-control text-soft underline hover:text-ink">All {plural(state.videos.length, "video")}</Link>
          </div>
          <ul className="mt-4 grid grid-cols-2 gap-x-4 gap-y-7 sm:gap-x-6 md:grid-cols-3 xl:grid-cols-5">
            {state.videos.slice(0, 5).map((v) => <li key={v.id}><VideoCard video={v} still={stillOf(state, v)} /></li>)}
          </ul>
        </section>
      )}
    </div>
  );
}

/** The picture to show for a video that has none yet: the clothes it is made with. */
export const stillOf = (state: State, video: { avatar: string; look: string | null }) => {
  const avatar = state.avatars.find((a) => a.id === video.avatar);
  return avatar?.looks.find((l) => l.id === video.look)?.poster ?? avatar?.poster ?? null;
};

/** One person with every look, and the way to add another one. */
function Person({ avatar, videos }: { avatar: Avatar; videos: number }) {
  const { refresh } = useLive();
  const [asking, setAsking] = useState(false);
  const busy = avatar.looks.some((l) => working(l.job)) || working(avatar.voice_job);
  const voice = avatar.voice.ready ? avatar.voice.kind === "trained" ? "Voice is trained" : "Voice is copied from a sample" : "No voice yet";
  return (
    <section aria-label={avatar.name} className="mt-8 first-of-type:mt-6">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <Name label={`the name of ${avatar.name}`} value={avatar.name} most={60} heading onSave={(name) => patch(`avatars/${avatar.id}`, { name })} />
        {avatar.voice.ready
          ? <Link href={`/?a=${avatar.id}&step=voice`} className="rounded-control text-soft underline hover:text-ink">{voice}</Link>
          : <span className="text-soft">{voice}</span>}
        <Button look="quiet" size="icon" className="ml-auto" aria-label={`Delete ${avatar.name}`} disabled={busy} onClick={() => setAsking(true)}><Trash2 aria-hidden /></Button>
      </div>
      <ul className="mt-3 grid grid-cols-2 gap-x-4 gap-y-8 sm:gap-x-6 md:grid-cols-3 xl:grid-cols-5">
        {avatar.looks.map((look) => <LookCard key={look.id} look={look} avatar={avatar} />)}
        <li>
          <Link href={`/?a=${avatar.id}&l=new`} className="flex aspect-[4/5] flex-col items-center justify-center gap-3 rounded-screen border border-dashed border-soft/60 px-4 text-center transition-colors hover:border-ink hover:bg-hover">
            <Plus className="size-6" aria-hidden />
            <span className="font-medium">Add a look</span>
            <span className="text-soft">Other clothes or another room, same voice</span>
          </Link>
        </li>
      </ul>
      <Confirm open={asking} onClose={() => setAsking(false)} title={`Delete ${avatar.name}?`} yes="Delete everything"
        text={`Every look, the voice, the training${videos ? ` and ${plural(videos, "finished video")}` : ""} are deleted from this app. Your original files in other folders are not touched. This cannot be undone.`}
        onYes={async () => { await remove(`avatars/${avatar.id}`); await refresh(); toast("Avatar deleted"); }} />
    </section>
  );
}

function LookCard({ look, avatar }: { look: Look; avatar: Avatar }) {
  const { refresh } = useLive();
  const [asking, setAsking] = useState(false);
  const ready = look.step === "ready", href = `/?a=${avatar.id}&l=${look.id}`;
  return (
    <li>
      <Link href={href} aria-label={`${look.name}: ${ready ? "write a script" : "go on"}`} className="group relative block aspect-[4/5] overflow-hidden rounded-screen bg-screen">
        {look.poster
          ? <img src={look.poster} alt="" className="absolute inset-0 size-full object-cover object-[50%_25%] transition-opacity group-hover:opacity-90" />
          : <span aria-hidden className="absolute inset-0 flex">{[40, 35.5, 32, 28.5, 25, 21.5].map((l, i) => <span key={l} className={i === 0 ? "flex-1 bg-bar-1" : "flex-1"} style={i ? { background: `oklch(${l / 100} 0 0)` } : undefined} />)}</span>}
      </Link>
      <div className="mt-2.5 flex items-start gap-1">
        <div className="min-w-0 flex-1">
          <Name label={`the name of the look ${look.name}`} value={look.name} most={40} onSave={(name) => patch(`looks/${look.id}`, { name })} />
          <p className="text-soft tabular-nums">{status(look)}</p>
        </div>
        {avatar.looks.length > 1 && <Button look="quiet" size="icon" className="-mr-2 -mt-1.5" aria-label={`Delete the look ${look.name}`} disabled={working(look.job)} onClick={() => setAsking(true)}><Trash2 aria-hidden /></Button>}
      </div>
      <Button asChild look={ready ? "main" : "plain"} size="small" className="mt-2.5"><Link href={href}>{ready ? "Write a script" : "Go on"}</Link></Button>
      <Confirm open={asking} onClose={() => setAsking(false)} title={`Delete “${look.name}”?`} yes="Delete this look"
        text={`${look.linked ? "The link to the trained face is removed. The trained files in the other folder stay as they are." : "The videos you added for it and its training are deleted from this app."} Finished videos stay. This cannot be undone.`}
        onYes={async () => { await remove(`looks/${look.id}`); await refresh(); toast("Look deleted"); }} />
    </li>
  );
}

/** A name that can be changed where it stands. */
function Name({ label, value, most, heading, onSave }: { label: string; value: string; most: number; heading?: boolean; onSave: (name: string) => Promise<unknown> }) {
  const { refresh } = useLive();
  const [editing, setEditing] = useState(false), [text, setText] = useState(value);
  const save = async () => {
    setEditing(false);
    const name = text.trim();
    if (!name || name === value) { setText(value); return; }
    try { await onSave(name); await refresh(); } catch (e) { toast.error((e as Error).message); setText(value); }
  };
  if (editing) return (
    <input aria-label={`Change ${label}`} name="name" autoComplete="off" autoFocus value={text} maxLength={most} onChange={(e) => setText(e.target.value)} onBlur={save}
      onKeyDown={(e) => { if (e.key === "Enter") void save(); if (e.key === "Escape") { setText(value); setEditing(false); } }} className="h-9 w-full max-w-64 rounded-control border border-ink bg-paper px-3 text-base font-semibold" />
  );
  const button = (
    <button type="button" aria-label={`${value}. Change ${label}`} onClick={() => { setText(value); setEditing(true); }} className="group/name flex max-w-full items-center gap-2 rounded-control text-left">
      <span className={cn("truncate", !heading && "font-medium")}>{value}</span>
      <Pencil className="size-3.5 shrink-0 text-soft group-hover/name:text-ink" aria-hidden />
    </button>
  );
  return heading ? <h2 className="min-w-0 text-lg">{button}</h2> : button;
}
