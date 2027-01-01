"use client";

import { LoaderCircle, Plus, Trash2, Video } from "lucide-react";
import Link from "next/link";
import { useRef, useState } from "react";
import { Monitor, Question } from "@/components/monitor";
import { Button, cn, Note } from "@/components/ui";
import { remove, upload, type AvatarFull, type Clip, type LookFull } from "@/lib/api";
import { clock } from "@/lib/format";
import { useLive } from "@/lib/live";
import type { Recorder } from "@/lib/record";
import { Examples, Filming, Guide, type Tip } from "./camera";
import { Before } from "./look";

export type Sending = { key: string; name: string; share: number; error?: string };

/** Send files one after the other and show how far each one is. */
export function useSending(avatar: string, role: "video" | "voice", look?: string) {
  const { refresh } = useLive();
  const [sending, setSending] = useState<Sending[]>([]);
  const send = async (files: File[]) => {
    const list = files.map((file) => ({ file, key: `${file.name}-${file.size}-${performance.now()}` }));
    setSending((old) => [...old.filter((s) => !s.error), ...list.map(({ file, key }) => ({ key, name: file.name, share: 0 }))]);
    for (const { file, key } of list) {
      const change = (values: Partial<Sending>) => setSending((old) => old.map((s) => (s.key === key ? { ...s, ...values } : s)));
      try {
        await upload(`avatars/${avatar}/clips`, file, { role, ...(look ? { look } : {}) }, (share) => change({ share }));
        await refresh();
        setSending((old) => old.filter((s) => s.key !== key));
      } catch (e) { change({ error: (e as Error).message }); }
    }
  };
  return { sending, send, forget: (key: string) => setSending((old) => old.filter((s) => s.key !== key)) };
}

export function Videos({ avatar, look, camera, tip, film, chosen, onChoose, onNext }: {
  avatar: AvatarFull; look: LookFull; camera: Recorder; tip: Tip; film: ReturnType<typeof useSending>; chosen: string | null; onChoose: (id: string) => void; onNext: () => void;
}) {
  const clips = look.clips;
  const { sending, send, forget } = film;
  const locked = !!look.trained.steps || (!!look.job && look.job.state !== "failed");
  const looks = clips.filter((c) => c.report && !c.report.errors.length && c.report.look?.some(Boolean)).map((c) => c.report!.look!);
  const mixed = looks.some((a) => looks.some((b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) > 32));
  const first = clips.length + sending.length === 0;
  const me = avatar.consent.who === "me", more = avatar.looks.length > 1;

  if (camera.ready) return <Filming camera={camera} tip={tip} />;
  return (
    <Question title={first ? (more ? `Add videos for “${look.name}”` : me ? "Add videos of you talking" : `Add videos of ${avatar.name} talking`) : more ? `Videos of “${look.name}”` : locked ? "The videos" : "Your videos"} id="videos">
      {first ? (
        <Examples />
      ) : (
        <div>
          <p className="text-soft" aria-live="polite">
            {look.checking || sending.some((s) => !s.error) ? "Checking your files…" : <>
              <span className="font-medium tabular-nums text-ink">{clock(look.seconds)}</span> of usable video.{" "}
              {!look.enough ? `At least ${look.min_seconds} seconds are needed.` : look.seconds < 120 ? "That is enough to start. Two minutes or more looks better." : "That is plenty."}
            </>}
          </p>
          {mixed && <Note state="warn" className="mt-3">The clothes or the light are different between these videos. Give other clothes a look of their own, or the avatar will jump between them.</Note>}
        </div>
      )}
      {!first && (
        <ul className="divide-y divide-line border-y border-line">
          {clips.map((clip) => <ClipRow key={clip.id} clip={clip} locked={locked} chosen={chosen === clip.id} onChoose={() => onChoose(clip.id)} />)}
          {sending.map((s) => <SendingRow key={s.key} sending={s} onForget={() => forget(s.key)} />)}
        </ul>
      )}
      {!locked && (
        <div className="space-y-3">
          <Drop accept="video/*,.mkv,.mov,.mp4,.m4v,.avi,.webm" onFiles={send} big={first} label={first ? "Choose videos" : "Add more"} />
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <Button look="plain" onClick={camera.open}><Video aria-hidden />Film now</Button>
            <span className="text-soft">with a text to read on the screen</span>
          </div>
          {camera.error && <Note state="bad">{camera.error}</Note>}
        </div>
      )}
      {locked && <p className="text-soft">This look was trained with these videos, so they stay. For other clothes or another room, <Link href={`/?a=${avatar.id}&l=new`} className="text-ink underline">add a look</Link>.</p>}
      {first ? <Before avatar={avatar} /> : <Button disabled={!look.enough || look.checking} onClick={onNext}>Continue</Button>}
    </Question>
  );
}

export function Drop({ accept, onFiles, big, label }: { accept: string; onFiles: (files: File[]) => void; big: boolean; label: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); onFiles([...e.dataTransfer.files]); }}
      className={cn("flex flex-wrap items-center gap-x-4 gap-y-3 rounded-control border border-dashed px-4 transition-colors", big ? "py-8" : "py-4", over ? "border-ink bg-hover" : "border-soft/60")}>
      <input ref={input} type="file" multiple accept={accept} className="sr-only" tabIndex={-1} aria-label={label}
        onChange={(e) => { onFiles([...(e.target.files ?? [])]); e.target.value = ""; }} />
      <Button look={big ? "main" : "plain"} onClick={() => input.current?.click()}><Plus aria-hidden />{label}</Button>
      <span className="text-soft max-sm:hidden">or drop them here</span>
    </div>
  );
}

export function SendingRow({ sending, onForget }: { sending: Sending; onForget: () => void }) {
  return (
    <li className="flex items-center gap-3 py-3">
      <div className="min-w-0 flex-1">
        <p className="truncate font-medium">{sending.name}</p>
        {sending.error ? <Note state="bad" className="mt-0.5">{sending.error}</Note> : (
          <div className="mt-2 h-1.5 overflow-hidden bg-line" role="progressbar" aria-label={`Adding ${sending.name}`} aria-valuenow={Math.round(sending.share * 100)}>
            <div className="h-full origin-left bg-ink transition-transform" style={{ transform: `scaleX(${sending.share})` }} />
          </div>
        )}
      </div>
      {sending.error && <Button look="quiet" size="small" onClick={onForget}>OK</Button>}
    </li>
  );
}

export function ClipRow({ clip, locked, chosen, onChoose }: { clip: Clip; locked: boolean; chosen: boolean; onChoose: () => void }) {
  const { refresh } = useLive();
  const [busy, setBusy] = useState(false);
  const report = clip.report;
  const drop = async () => { setBusy(true); try { await remove(`clips/${clip.id}`); await refresh(); } finally { setBusy(false); } };
  return (
    <li className="flex items-start gap-3 py-3">
      <button type="button" onClick={onChoose} aria-pressed={chosen} className="flex min-w-0 flex-1 items-start gap-3 rounded-control text-left">
        <span className={cn("relative h-14 w-14 shrink-0 overflow-hidden rounded-[8px] bg-screen", chosen && "ring-2 ring-ink ring-offset-2 ring-offset-wall")}>
          {clip.poster && <img src={clip.poster} alt="" width={56} height={56} className="size-full object-cover" />}
        </span>
        <span className="min-w-0 flex-1">
          <span className="block truncate font-medium">{clip.name}</span>
          {!report ? <span className="mt-0.5 flex items-center gap-2 text-soft"><LoaderCircle className="size-4 animate-spin" aria-hidden />Checking…</span> : <>
            {report.errors.map((e) => <Note key={e} state="bad" className="mt-0.5">{e}</Note>)}
            {!report.errors.length && !report.warnings.length && <Note state="good" className="mt-0.5 text-soft">{clock(report.seconds)}, good to use</Note>}
            {!report.errors.length && report.warnings.map((w) => <Note key={w} state="warn" className="mt-0.5">{w}</Note>)}
          </>}
        </span>
      </button>
      {(!locked || !!report?.errors.length) && (
        <Button look="quiet" size="icon" busy={busy} disabled={!report} aria-label={`Remove ${clip.name}`} onClick={drop}>{!busy && <Trash2 aria-hidden />}</Button>
      )}
    </li>
  );
}

/** What the monitor shows in this step: the chosen video, or how to sit in front of the camera. */
export function VideosMonitor({ look, chosen }: { look: LookFull; chosen: string | null }) {
  const clips = look.clips, clip = clips.find((c) => c.id === chosen) ?? clips.find((c) => c.poster);
  if (!clip) return <Monitor done={1} label="How to sit in front of the camera" left="Face in the frame" right="Eyes to the camera"><Guide /></Monitor>;
  return (
    <Monitor done={1} label={clip.name} right={clip.report ? clock(clip.report.seconds) : null} left={clip.report?.width ? `${clip.report.width}×${clip.report.height}` : null}>
      <video key={clip.id} src={`/api/clips/${clip.id}/file`} poster={clip.poster ?? undefined} controls playsInline preload="metadata" className="absolute inset-0 size-full object-contain" />
    </Monitor>
  );
}
