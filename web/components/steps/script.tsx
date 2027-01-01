"use client";

import { ArrowLeft, Check } from "lucide-react";
import { useEffect, useState } from "react";
import { Monitor, Question } from "@/components/monitor";
import { Button, cn, Note, Suggestion } from "@/components/ui";
import { post, type AvatarFull, type LookFull, type Options, type Video } from "@/lib/api";
import { about, clock, day } from "@/lib/format";
import { useLive } from "@/lib/live";

const LIMIT = 4000;
const starters = (name: string) => [
  { title: "Say hello", text: `Hi, I'm ${name}. This video was made on my own computer. I typed these words, and my avatar says them for me.` },
  { title: "Thank a customer", text: "Hello! Thank you for your order. We are packing it today, and you will get a message as soon as it is on the way. If you have any question, just reply. I am happy to help." },
  { title: "Explain one idea", text: "Here is one idea that helps me every day. Write down the three things that matter most, and do the first one before you open your messages. Try it tomorrow. You will be surprised how calm the day feels." },
];

export type Draft = { script: string; options: Options; look: string | null };
type Estimate = { speech: number; work: number; known: boolean; room: number };

export function Script({ avatar, look, draft, onDraft, onMade }: { avatar: AvatarFull; look: LookFull; draft: Draft; onDraft: (d: Draft) => void; onMade: (video: Video) => void }) {
  const { state, refresh } = useLive();
  const [ask, setAsk] = useState<"words" | "clothes" | "how">("words");
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const words = draft.script.trim(), { options } = draft;
  const change = (more: Partial<Options>) => onDraft({ ...draft, options: { ...options, ...more } });
  useEffect(() => {
    if (words.length < 2) { setEstimate(null); return; }
    const wait = setTimeout(() => void post<Estimate>("estimate", { avatar: avatar.id, look: look.id, script: words, options }).then(setEstimate).catch(() => setEstimate(null)), 250);
    return () => clearTimeout(wait);
  }, [words, options, avatar.id, look.id]);
  const make = async () => {
    setBusy(true);
    setError(null);
    try { const video = await post<Video>("videos", { avatar: avatar.id, look: look.id, script: words, options: { ...options, shape: look.wide ? options.shape : "filmed" } }); await refresh(); onMade(video); }
    catch (e) { setError((e as Error).message); setBusy(false); }
  };
  const ready = avatar.looks.filter((l) => l.step === "ready"), several = ready.length > 1;
  const last = (id: string) => state?.videos.find((v) => v.look === id)?.created;

  if (ask === "words") return (
    <Question title={avatar.consent.who === "me" ? "What do you want to say?" : `What should ${avatar.name} say?`} id="words">
      <div>
        <textarea aria-label="Script" autoFocus value={draft.script} maxLength={LIMIT} rows={8} placeholder="Type or paste the words here…"
          onChange={(e) => onDraft({ ...draft, script: e.target.value })}
          className="block min-h-48 w-full resize-y rounded-control border border-line bg-paper px-4 py-3.5 text-base placeholder:text-soft focus-visible:border-ink" />
        <p className="mt-2 flex justify-between gap-4 text-soft tabular-nums" aria-live="polite">
          <span>{estimate ? `About ${clock(estimate.speech)} long` : "English only for now"}</span>
          {draft.script.length > LIMIT * 0.8 && <span>{(LIMIT - draft.script.length).toLocaleString("en")} letters left</span>}
        </p>
      </div>
      {!words && (
        <div>
          <p className="font-medium">Or start with one of these</p>
          <div className="mt-2.5 flex flex-wrap gap-2">{starters(avatar.name).map((s) => <Suggestion key={s.title} onClick={() => onDraft({ ...draft, script: s.text })}>{s.title}</Suggestion>)}</div>
        </div>
      )}
      {estimate && estimate.speech > estimate.room && <Note state="warn">This is longer than your videos ({clock(estimate.room)}), so some movements will be used twice.</Note>}
      <Button disabled={words.length < 2} onClick={() => setAsk(several ? "clothes" : "how")}>Continue</Button>
    </Question>
  );
  if (ask === "clothes") return (
    <Question title="Which look for this video?" id="clothes">
      <div role="radiogroup" aria-label="Which look for this video?" className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        {ready.map((l) => {
          const on = l.id === look.id, used = last(l.id);
          return (
            <label key={l.id} className="cursor-pointer">
              <input type="radio" name="clothes" value={l.id} checked={on} onChange={() => onDraft({ ...draft, look: l.id })} className="peer sr-only" />
              <span className={cn("relative block aspect-[4/5] overflow-hidden rounded-control bg-screen peer-focus-visible:outline-2 peer-focus-visible:outline-offset-4 peer-focus-visible:outline-ink", on && "ring-2 ring-ink ring-offset-2 ring-offset-wall")}>
                {l.poster && <img src={l.poster} alt="" className="size-full object-cover object-[50%_25%]" />}
                {on && <span className="absolute right-2 top-2 grid size-6 place-items-center rounded-full bg-ink text-wall"><Check className="size-4" strokeWidth={3} aria-hidden /></span>}
              </span>
              <span className="mt-2 block truncate font-medium">{l.name}</span>
              <span className="block text-soft tabular-nums">{used ? `Last used ${day(used).split(",")[0]}` : "Not used yet"}</span>
            </label>
          );
        })}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => setAsk("how")}>Continue</Button>
        <Button look="quiet" onClick={() => setAsk("words")}><ArrowLeft aria-hidden />Back</Button>
      </div>
    </Question>
  );
  return (
    <Question title="How should it look?" id="how">
      <Choice title="Movement" name="movement" value={options.movement} onPick={(movement) => change({ movement })}
        items={[{ id: "calm", title: "Calm", text: "The head moves a little and the room stands still." }, { id: "natural", title: "As filmed", text: "All the movement from your videos." }]} />
      {look.wide && <Choice title="Shape" name="shape" value={options.shape} onPick={(shape) => change({ shape })}
        items={[{ id: "upright", title: "Upright, 9:16", text: "For reels, stories and phones." }, { id: "filmed", title: "As filmed", text: "Wide, like your videos." }]} />}
      <Choice title="Extra training" name="polish" value={options.polish ? "yes" : "no"} onPick={(v) => change({ polish: v === "yes" })}
        items={[{ id: "no", title: "No", text: "Good for most videos." }, { id: "yes", title: "Yes", text: "Learns this one video longer. The skin looks sharper." }]} />
      <p className="text-soft">You get it in Full HD first. When you say that it is good, the app makes the 4K version.</p>
      {error && <Note state="bad">{error}</Note>}
      <div className="flex flex-wrap items-center gap-2">
        <Button busy={busy} onClick={make}>Make the video</Button>
        <Button look="quiet" onClick={() => setAsk(several ? "clothes" : "words")}><ArrowLeft aria-hidden />Back</Button>
        {estimate && <span className="text-soft tabular-nums">Takes {about(estimate.work)}{estimate.known ? "" : " on an M5 Pro"}</span>}
      </div>
    </Question>
  );
}

function Choice<T extends string>({ title, name, items, value, onPick }: {
  title: string; name: string; value: T; onPick: (id: T) => void; items: { id: T; title: string; text: string }[];
}) {
  return (
    <fieldset>
      <legend className="font-medium">{title}</legend>
      <div className="mt-2 grid grid-cols-2 gap-2">
        {items.map((item) => (
          <label key={item.id} className={cn("rounded-control border bg-paper px-3.5 py-3 transition-colors has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink",
            "cursor-pointer", value === item.id ? "border-ink shadow-[inset_0_0_0_1px_var(--ink)]" : "border-line hover:bg-hover")}>
            <input type="radio" name={name} value={item.id} checked={value === item.id} onChange={() => onPick(item.id)} className="sr-only" />
            <span className="block font-medium">{item.title}</span>
            <span className="mt-0.5 block text-soft">{item.text}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** The script as a teleprompter shows it. */
export function ScriptMonitor({ avatar, look, draft }: { avatar: AvatarFull; look: LookFull; draft: Draft }) {
  const words = draft.script.trim();
  return (
    <Monitor done={4} label="Your script on the screen" left={avatar.looks.length > 1 ? look.name : avatar.name}>
      {look.poster && <img src={look.poster} alt="" className={cn("absolute inset-0 size-full transition-opacity duration-300", words ? "object-cover opacity-20" : "object-contain")} />}
      {words && (
        <div tabIndex={0} className="absolute inset-0 overflow-y-auto px-6 pb-8 pt-16 sm:px-12 sm:pt-20">
          <p className="mx-auto max-w-[34ch] whitespace-pre-wrap text-lg font-medium leading-snug sm:text-xl sm:leading-[1.35]">{words}</p>
        </div>
      )}
    </Monitor>
  );
}
