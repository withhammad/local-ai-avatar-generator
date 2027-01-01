"use client";

import { Download, Pencil, Play, Repeat2, Sparkles, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { Confirm } from "@/components/confirm";
import { Monitor, Question } from "@/components/monitor";
import { onScreen, Progress, working } from "@/components/progress";
import { Button, cn, Note } from "@/components/ui";
import { patch, post, remove, type Video, type VideoResult } from "@/lib/api";
import { about, clock, day, plural } from "@/lib/format";
import { useLive } from "@/lib/live";

/** One video: its progress while it is made, then what can be done with it. */
export function VideoDetails({ video, onGone, again }: { video: Video; onGone: () => void; again: React.ReactNode }) {
  const { refresh } = useLive();
  const router = useRouter();
  const [asking, setAsking] = useState(false), [busy, setBusy] = useState<string | null>(null), [error, setError] = useState<string | null>(null);
  const { result, job } = video, bigger = job?.kind === "bigger" && job.state !== "done";
  const act = async (name: string, what: () => Promise<void>) => {
    setBusy(name);
    setError(null);
    try { await what(); await refresh(); } catch (e) { setError((e as Error).message); } finally { setBusy(null); }
  };
  const another = (what: "movement" | "voice") => act(what, async () => {
    const made = await post<Video>("videos", { avatar: video.avatar, look: video.look, script: video.script, title: video.title, options: video.options, voice_of: what === "movement" ? video.id : null });
    await refresh();
    router.push(`/videos?v=${made.id}`);
    window.scrollTo({ top: 0 });
  });
  const bin = <Button look="quiet" className="-ml-4" onClick={() => setAsking(true)} disabled={working(job)}><Trash2 aria-hidden />Delete</Button>;
  const change = <Button asChild look="plain"><Link href={`/?a=${video.avatar}&step=script&from=${video.id}`}><Repeat2 aria-hidden />Change the script</Link></Button>;
  return (
    <>
      {!result ? (
        <Question title={working(job) ? "Your video is being made" : job?.state === "failed" ? "The video stopped" : "The video is paused"} id={video.id}>
          {job && (job.stages.find((s) => s.id === "voice")?.done ?? 0) >= 1 && (
            <div>
              <p className="font-medium">The voice is ready. Listen already</p>
              <audio controls preload="metadata" src={`/api/videos/${video.id}/voice`} className="mt-2 h-11 w-full" />
              <p className="mt-2 text-soft">{working(job) ? "Not what you meant? Stop here and change the words, before the picture is made." : "Not what you meant? Change the script and start a new video."}</p>
            </div>
          )}
          {job && <Progress job={job} color="bg-bar-6" stopped="Finished steps are saved. Go on whenever you like." also={change} />}
          {!working(job) && bin}
        </Question>
      ) : (
        <Question title={video.file_4k ? "Your video, in 4K" : bigger ? job?.state === "failed" ? "4K stopped" : working(job) ? "Making it 4K" : "4K is paused" : video.can_4k ? "Is it good?" : "Your video"} id={`${video.id}-ready`}>
          <Title video={video} />
          {bigger && !video.file_4k && <Progress job={job!} color="bg-bar-6" stopped="Finished pictures are saved. Go on whenever you like." />}
          {video.can_4k && !bigger && <p className="text-soft">This is Full HD, made for a first look. Watch the mouth, the hands and the end. When you like it, make the 4K version of exactly this video.</p>}
          {error && <Note state="bad">{error}</Note>}
          <div className="flex flex-wrap gap-2">
            {video.can_4k && !bigger && <Button busy={busy === "4k"} onClick={() => act("4k", async () => { await post(`videos/${video.id}/bigger`); })}><Sparkles aria-hidden />It is good, make it 4K</Button>}
            {video.file_4k && <Button asChild><a href={`${video.file_4k}&download=true`} download><Download aria-hidden />Download 4K</a></Button>}
            <Button asChild look={video.file_4k || video.can_4k ? "plain" : "main"}><a href={`${video.file}?download=true`} download><Download aria-hidden />Download{video.can_4k || video.file_4k ? " Full HD" : ""}</a></Button>
          </div>
          {video.can_4k && !bigger && video.seconds_4k && <p className="-mt-3 text-soft tabular-nums">4K takes {about(video.seconds_4k)}.</p>}
          <div>
            <p className="font-medium">Checked for you</p>
            <ul className="mt-2.5 space-y-2.5"><Checks result={result} /></ul>
          </div>
          {video.look && (
            <div>
              <p className="font-medium">{video.can_4k && !bigger ? "Not yet? Make another take" : "Make another take"}</p>
              <div className="mt-2.5 flex flex-wrap gap-2">
                <Button look="plain" size="small" busy={busy === "movement"} onClick={() => another("movement")}>Other movement</Button>
                <Button look="plain" size="small" busy={busy === "voice"} onClick={() => another("voice")}>Say it another way</Button>
                {again}
              </div>
              <p className="mt-2 text-soft">It becomes a new video. This one stays.</p>
            </div>
          )}
          <dl className="divide-y divide-line border-y border-line text-soft">
            <Fact name="Length" value={clock(result.seconds)} /><Fact name="Size" value={result.big ? `${result.big.width} × ${result.big.height}` : `${result.width} × ${result.height}`} />
            {video.look_name && <Fact name="Look" value={video.look_name} />}
            <Fact name="Made" value={`${day(video.created)}, took ${about(result.made_in).replace("about ", "")}`} />
          </dl>
          <details className="group">
            <summary className="cursor-pointer rounded-control font-medium">Script</summary>
            <p className="mt-2 whitespace-pre-wrap text-soft">{video.script}</p>
          </details>
          {bin}
        </Question>
      )}
      <Confirm open={asking} onClose={() => setAsking(false)} title="Delete this video?" text={`“${video.title}” is deleted from this computer. This cannot be undone.`} yes="Delete"
        onYes={async () => { await remove(`videos/${video.id}`); onGone(); await refresh(); toast("Video deleted"); }} />
    </>
  );
}

/** What the app looked at before it called the video finished. Every line comes from a measurement of this video. */
function Checks({ result }: { result: VideoResult }) {
  const { joins = [], judge } = result, seen = joins.filter((j) => j.visible);
  const late = judge && judge.confidence >= 2 ? judge.late : result.late ?? 0;
  const follows = (result.lips ?? 1) >= 0.8 && Math.abs(late) <= 1;
  return (
    <>
      <li>{result.wrong_words === 0
        ? <Note state="good">Every word is right. The app listened to all {plural(result.words, "word")}.</Note>
        : <Note state="warn">{plural(result.wrong_words, "word")} of {result.words} may sound different from your script. Listen once before you share it.{result.heard && <span className="mt-1 block text-soft">The app heard: “{result.heard}”</span>}</Note>}</li>
      {result.lips != null && <li>{follows
        ? <Note state="good">The lips follow the voice ({Math.round(result.lips * 100)}% match){judge ? ", and a second, independent check found them on time" : ""}.</Note>
        : <Note state="warn">{Math.abs(late) > 1 ? `The lips are about ${(Math.abs(late) / 25).toFixed(2)} seconds too ${late > 0 ? "late" : "early"}.` : `The lips follow the voice only partly (${Math.round(result.lips * 100)}% match). Extra training on this video can help.`}</Note>}</li>}
      {result.joins && <li>
        <Note state={seen.length ? "warn" : "good"}>{!joins.length ? "The movement is one piece, without a change." : seen.length ? `${plural(seen.length, "change")} of movement may be visible. Look at ${seen.length === 1 ? "it" : "them"}:` : `${plural(joins.length, "change")} of movement, all smooth. Look at ${joins.length === 1 ? "it" : "them"}:`}
          {joins.length > 0 && (
            <span className="mt-1.5 flex flex-wrap gap-1.5">
              {joins.map((j) => (
                <button key={j.at} type="button" onClick={() => watch(j.at)} aria-label={`Play the change at ${clock(j.at)}${j.visible ? ", it may be visible" : ""}`}
                  className={cn("inline-flex h-8 items-center gap-1.5 rounded-control border px-2.5 tabular-nums transition-colors hover:bg-hover", j.visible ? "border-warn" : "border-line")}>
                  <Play className="size-3 fill-current" aria-hidden />{clock(j.at)}
                </button>
              ))}
            </span>
          )}
        </Note></li>}
      <li><Note state="good">It carries the AI label, in the picture and in the file.</Note></li>
    </>
  );
}

/** Play the big picture from just before a place. */
function watch(at: number) {
  const film = document.querySelector<HTMLVideoElement>("#film");
  if (!film) return;
  film.currentTime = Math.max(0, at - 1);
  void film.play();
  film.scrollIntoView({ block: "nearest" });
}

const Fact = ({ name, value }: { name: string; value: string }) => (
  <div className="flex justify-between gap-4 py-2.5"><dt>{name}</dt><dd className="text-right tabular-nums text-ink">{value}</dd></div>
);

function Title({ video }: { video: Video }) {
  const { refresh } = useLive();
  const [editing, setEditing] = useState(false), [text, setText] = useState(video.title);
  useEffect(() => setText(video.title), [video.title]);
  const save = async () => {
    setEditing(false);
    if (!text.trim() || text.trim() === video.title) { setText(video.title); return; }
    try { await patch(`videos/${video.id}`, { title: text.trim() }); await refresh(); } catch (e) { toast.error((e as Error).message); setText(video.title); }
  };
  if (editing) return (
    <form onSubmit={(e) => { e.preventDefault(); void save(); }}>
      <input aria-label="Title" name="video-title" autoComplete="off" autoFocus value={text} maxLength={80} onChange={(e) => setText(e.target.value)} onBlur={save} onKeyDown={(e) => { if (e.key === "Escape") { setText(video.title); setEditing(false); } }}
        className="h-11 w-full rounded-control border border-ink bg-paper px-3 text-base" />
    </form>
  );
  return (
    <div className="flex items-start gap-1">
      <p className="min-w-0 flex-1 py-2 text-base">{video.title}</p>
      <Button look="quiet" size="icon" aria-label="Change the title" onClick={() => setEditing(true)}><Pencil aria-hidden /></Button>
    </div>
  );
}

export function VideoMonitor({ video, still, done }: { video: Video; still: string | null; done: number }) {
  const { result, job } = video;
  if (result && video.file) return (
    <Monitor done={6} label={video.title}>
      <video id="film" key={video.file_4k ?? video.file} src={video.file_4k ?? video.file} poster={video.poster ?? undefined} controls playsInline preload="metadata" className="absolute inset-0 size-full object-contain" />
    </Monitor>
  );
  const stage = job?.stages.find((s) => s.id === job.stage);
  return (
    <Monitor done={done} label="Your video is being made" left={job ? onScreen(job, stage?.title) : null} right={job ? `${Math.floor(job.progress * 100)}%` : null}>
      {still && <img src={still} alt="" className="absolute inset-0 size-full object-cover opacity-20" />}
      <div tabIndex={0} className="absolute inset-0 overflow-y-auto px-6 pb-8 pt-16 sm:px-12 sm:pt-20">
        <p className="mx-auto max-w-[34ch] whitespace-pre-wrap text-lg font-medium leading-snug sm:text-xl sm:leading-[1.35]">{video.script}</p>
      </div>
    </Monitor>
  );
}
