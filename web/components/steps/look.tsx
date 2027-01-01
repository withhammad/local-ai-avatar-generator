"use client";

import { ArrowLeft, FolderSearch } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Monitor, Question } from "@/components/monitor";
import { Answer, Button, cn, Field, Note, Skeleton, Suggestion } from "@/components/ui";
import { post, type AvatarFull, type Found, type LookFull } from "@/lib/api";
import { plural } from "@/lib/format";
import { useLive } from "@/lib/live";

const IDEAS = ["White shirt", "Dark suit", "T-shirt", "Hoodie", "At the office", "At home"];

/** A new look: same person, same voice, other clothes or another room. */
export function NewLook({ avatar, onMade }: { avatar: AvatarFull; onMade: (look: LookFull) => void }) {
  const { refresh } = useLive();
  const [name, setName] = useState(""), [busy, setBusy] = useState(false), [error, setError] = useState<string | null>(null);
  const free = IDEAS.filter((idea) => !avatar.looks.some((l) => l.name.toLowerCase() === idea.toLowerCase()));
  const make = async () => {
    setBusy(true);
    setError(null);
    try { const look = await post<LookFull>(`avatars/${avatar.id}/looks`, { name: name.trim() }); await refresh(); onMade(look); }
    catch (e) { setError((e as Error).message); setBusy(false); }
  };
  return (
    <Question title={avatar.consent.who === "me" ? "What are you wearing this time?" : `What is ${avatar.name} wearing this time?`} id="new-look">
      <form className="space-y-6" onSubmit={(e) => { e.preventDefault(); if (name.trim()) void make(); }}>
        <div className="space-y-3">
          <Field label="Name of this look" name="look" autoComplete="off" autoFocus maxLength={40} value={name} onChange={(e) => setName(e.target.value)}
            hint="Every look is trained with its own videos, a minute or more. The voice stays the same." />
          <div className="flex flex-wrap gap-2">{free.map((idea) => <Suggestion key={idea} onClick={() => setName(idea)}>{idea}</Suggestion>)}</div>
        </div>
        {error && <Note state="bad">{error}</Note>}
        <div className="flex flex-wrap gap-2">
          <Button type="submit" disabled={!name.trim()} busy={busy}>Continue</Button>
          <Button asChild look="quiet"><Link href="/"><ArrowLeft aria-hidden />Back</Link></Button>
        </div>
      </form>
      <Before avatar={avatar} />
    </Question>
  );
}

/** The way in for somebody who trained an avatar with other tools before. */
export const Before = ({ avatar }: { avatar: AvatarFull }) => (
  <p className="text-soft">Is there a face on this computer that was trained before? <Link href={`/?a=${avatar.id}&l=trained`} className="rounded-control text-ink underline">Use it without training</Link></p>
);

const short = (name: string) => { const word = name.split(/[-_ ]+/).filter(Boolean).at(-1) ?? name; return word.charAt(0).toUpperCase() + word.slice(1); };

/** Point to a folder, see what is in it, choose what to use. Nothing in that folder is changed or copied. */
export function Trained({ avatar, onFound, onDone }: { avatar: AvatarFull; onFound: (found: Found | null) => void; onDone: (look: string | null) => void }) {
  const { state, refresh } = useLive();
  const known = state?.trained_folders ?? [];
  const [folder, setFolder] = useState(""), [found, setFound] = useState<Found | null>(null), [asking, setAsking] = useState(!known.length);
  const [names, setNames] = useState<Record<string, string>>({}), [voice, setVoice] = useState<string | null>(null), [share, setShare] = useState(true);
  const [busy, setBusy] = useState(false), [error, setError] = useState<string | null>(null);
  useEffect(() => onFound(found), [found, onFound]);
  const here = (path: string) => avatar.looks.some((l) => l.linked?.folder === path);
  const look = async (folders: string[]) => {
    setBusy(true);
    setError(null);
    try {
      for (const f of folders) {
        const more = await post<Found>("trained/find", { folder: f });
        setFound((old) => ({                                   // a face in one folder and a voice in another can be used together
          faces: [...(old?.faces ?? []).filter((x) => !more.faces.some((y) => y.folder === x.folder)), ...more.faces],
          voices: [...(old?.voices ?? []).filter((x) => !more.voices.some((y) => y.file === x.file)), ...more.voices],
        }));
      }
      setAsking(false);
      setFolder("");
    } catch (e) { setError((e as Error).message); setAsking(true); } finally { setBusy(false); }
  };
  const first = useRef(true);
  useEffect(() => { if (first.current && known.length) void look(known); first.current = false; });
  // the mouth belongs to the person, not to the clothes: the face that learned from much more video knows it best
  const teacher = found?.faces.filter((f) => f.motion).sort((a, b) => b.minutes - a.minutes)[0];
  const chosen = found?.faces.filter((f) => f.folder in names) ?? [];
  const helps = (f: Found["faces"][number]) => !!teacher && teacher.folder !== f.folder && (!f.motion || teacher.minutes > 1.5 * f.minutes);
  const use = async () => {
    setBusy(true);
    setError(null);
    try {
      const before = new Set(avatar.looks.filter((l) => l.linked).map((l) => l.id));
      const done = await post<AvatarFull>(`avatars/${avatar.id}/trained`, {
        voice, faces: chosen.map((f) => ({ folder: f.folder, name: names[f.folder].trim() || short(f.name), motion: helps(f) && (share || !f.motion) ? teacher!.folder : null })),
      });
      await refresh();
      onDone(done.looks.find((l) => l.linked && !before.has(l.id))?.id ?? null);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  };

  if (!asking && !found) return (
    <Question title="Looking for trained faces and voices…" id="looking"><div className="space-y-3">{known.map((f) => <Skeleton key={f} className="h-16" />)}</div></Question>
  );
  if (asking || !found) return (
    <Question title={found ? "Which other folder?" : "Where are the trained files?"} id="where">
      <form className="space-y-6" onSubmit={(e) => { e.preventDefault(); if (folder.trim()) void look([folder]); }}>
        <Field label="Folder" name="folder" autoComplete="off" spellCheck={false} autoFocus value={folder} onChange={(e) => setFolder(e.target.value)} placeholder="/Users/you/avatars"
          hint="In the Finder, click the folder with the right mouse button, hold the Option key and choose “Copy … as Pathname”. Then paste it here." />
        {error && <Note state="bad">{error}</Note>}
        <div className="flex flex-wrap gap-2">
          <Button type="submit" disabled={!folder.trim()} busy={busy}>{!busy && <FolderSearch aria-hidden />}Look in this folder</Button>
          {found ? <Button look="quiet" onClick={() => { setAsking(false); setError(null); }}><ArrowLeft aria-hidden />Back</Button>
            : <Button asChild look="quiet"><Link href="/"><ArrowLeft aria-hidden />Back</Link></Button>}
        </div>
      </form>
      <p className="text-soft">The app reads these files where they are. It does not change, move or copy the training.</p>
    </Question>
  );
  const nothing = !found.faces.length && !found.voices.length;
  return (
    <Question title={nothing ? "Nothing trained was found here" : "What should this avatar use?"} id="use">
      {nothing && <p className="text-soft">There is no trained face and no trained voice in this folder. A face folder holds “clips”, “crops” and “renderer”. A voice is a .pt file with a .wav sample of the same name next to it.</p>}
      {found.faces.length > 0 && (
        <fieldset>
          <legend className="font-medium">Looks</legend>
          <ul className="mt-2 divide-y divide-line border-y border-line">
            {found.faces.map((f) => {
              const on = f.folder in names, there = here(f.folder);
              return (
                <li key={f.folder} className="flex items-center gap-3 py-3">
                  <label className={cn("flex min-w-0 flex-1 items-center gap-3", there ? "opacity-50" : "cursor-pointer")}>
                    <input type="checkbox" checked={on || there} disabled={there} className="size-5 shrink-0 accent-ink"
                      onChange={(e) => setNames((old) => { const { [f.folder]: _, ...rest } = old; return e.target.checked ? { ...rest, [f.folder]: short(f.name) } : rest; })} />
                    <img src={f.picture} alt="" width={56} height={56} className="size-14 shrink-0 rounded-[8px] bg-screen object-cover object-[50%_25%]" />
                    <span className="min-w-0">
                      <span className="block truncate font-medium">{f.name}</span>
                      <span className="block text-soft tabular-nums">{there ? "Added already" : `${plural(f.videos, "video")}, ${f.minutes} min, ${f.width}×${f.height}`}</span>
                    </span>
                  </label>
                  {on && <input aria-label={`Name for ${f.name}`} name="look-name" autoComplete="off" value={names[f.folder]} maxLength={40} onChange={(e) => setNames((old) => ({ ...old, [f.folder]: e.target.value }))}
                    className="h-10 w-32 rounded-control border border-line bg-paper px-3 focus-visible:border-ink sm:w-40" />}
                </li>
              );
            })}
          </ul>
          {chosen.some(helps) && (
            <label className="mt-3 flex cursor-pointer items-start gap-3">
              <input type="checkbox" checked={share} onChange={(e) => setShare(e.target.checked)} className="mt-0.5 size-5 shrink-0 accent-ink" />
              <span>Take the mouth movement from “{teacher!.name}”<span className="block text-soft">It learned from {teacher!.minutes} minutes of video, so it knows this person’s mouth best.</span></span>
            </label>
          )}
        </fieldset>
      )}
      {found.voices.length > 0 && (
        <div role="radiogroup" aria-label="Voice" className="space-y-2.5">
          <p className="font-medium">Voice</p>
          <Answer name="voice" value="" checked={voice === null} onPick={() => setVoice(null)} title={avatar.voice.ready ? "Keep the voice as it is" : "No trained voice"}
            text={avatar.voice.ready ? undefined : "The voice is learned from the videos."} />
          {found.voices.map((v) => <Answer key={v.file} name="voice" value={v.file} checked={voice === v.file} onPick={() => setVoice(v.file)} title={v.name} text="Trained voice with a sample" />)}
        </div>
      )}
      {!nothing && <p className="text-soft">Use only files of {avatar.consent.who === "me" ? "your own face and voice" : `${avatar.name}, who agreed to this`}.</p>}
      {error && <Note state="bad">{error}</Note>}
      <div className="flex flex-wrap gap-2">
        {!nothing && <Button busy={busy} disabled={!chosen.length && !voice} onClick={use}>{chosen.length > 1 ? `Use these ${chosen.length} looks` : chosen.length ? "Use this look" : voice ? "Use this voice" : "Choose one"}</Button>}
        <Button look={nothing ? "main" : "quiet"} onClick={() => { setAsking(true); setError(null); }}>{nothing ? "Other folder" : "Add another folder"}</Button>
      </div>
    </Question>
  );
}

/** What the monitor shows while a look is added: the looks that are there, or the ones in the folder. */
export function LooksMonitor({ pictures, label }: { pictures: { name: string; src: string }[]; label: string }) {
  if (!pictures.length) return <Monitor done={1} label={label} />;
  const shown = pictures.slice(0, 6);
  return (
    <Monitor done={1} label={label} left={label}>
      <ul className="absolute inset-0 flex">
        {shown.map((p) => (
          <li key={p.name + p.src.slice(-24)} className="relative h-full min-w-0 flex-1 border-r border-black last:border-r-0">
            <img src={p.src} alt="" className="size-full object-cover object-[50%_25%]" />
            <span className="absolute inset-x-0 bottom-0 truncate bg-black/75 px-2 py-2 text-center text-xs sm:text-sm">{p.name}</span>
          </li>
        ))}
      </ul>
    </Monitor>
  );
}
