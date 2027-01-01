"use client";

import { ArrowLeft } from "lucide-react";
import { useEffect, useState } from "react";
import { Question } from "@/components/monitor";
import { Answer, Button, Field, Note } from "@/components/ui";
import { post, type AvatarFull } from "@/lib/api";
import { useLive } from "@/lib/live";

/** Who is it, what is the name, do you agree. Nothing can be added before the last answer. */
export function Agree({ onDone, onPart }: { onDone: (avatar: AvatarFull) => void; onPart: (part: number) => void }) {
  const { state, refresh } = useLive();
  const [ask, setAsk] = useState<"who" | "name" | "agree">("who");
  const [who, setWho] = useState<"me" | "other" | null>(null);
  const [person, setPerson] = useState("");
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const part = ((who ? 1 : 0) + (person.trim().length > 1 ? 1 : 0) + (agreed ? 0.8 : 0)) / 3;
  useEffect(() => onPart(part), [part, onPart]);

  const create = async () => {
    setBusy(true);
    setError(null);
    try {
      const avatar = await post<AvatarFull>("avatars", { name: person.trim(), consent: { who, person: person.trim(), agreed } });
      await refresh();
      onDone(avatar);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  };
  const back = (to: "who" | "name") => (
    <Button look="quiet" onClick={() => setAsk(to)}><ArrowLeft aria-hidden />Back</Button>
  );

  if (ask === "who") return (
    <Question title="Who is in the videos?">
      <p className="text-soft">An avatar copies a real face and a real voice, so that person has to agree first.</p>
      <div role="radiogroup" aria-label="Who is in the videos?" className="space-y-2.5">
        <Answer name="who" value="me" checked={who === "me"} onPick={() => setWho("me")} title="It’s me" text="My own face and my own voice." />
        <Answer name="who" value="other" checked={who === "other"} onPick={() => setWho("other")} title="Someone who agreed" text="They know about this avatar and said yes to it." />
      </div>
      <Button disabled={!who} onClick={() => setAsk("name")}>Continue</Button>
    </Question>
  );
  if (ask === "name") return (
    <Question title={who === "me" ? "What is your name?" : "What is their name?"}>
      <form className="space-y-6" onSubmit={(e) => { e.preventDefault(); if (person.trim().length > 1) setAsk("agree"); }}>
        <Field label="Name" name="name" autoComplete={who === "me" ? "name" : "off"} autoFocus maxLength={60} value={person} onChange={(e) => setPerson(e.target.value)}
          hint="It is saved with the agreement, on this computer only." />
        <div className="flex gap-2"><Button type="submit" disabled={person.trim().length < 2}>Continue</Button>{back("who")}</div>
      </form>
    </Question>
  );
  return (
    <Question title="Do you agree?">
      <label className="flex cursor-pointer items-start gap-3.5 rounded-control border border-line bg-paper px-4 py-4 has-checked:border-ink">
        <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} className="mt-1 size-5 shrink-0 accent-ink" />
        <span className="text-base">{state?.consent_text}</span>
      </label>
      <ul className="space-y-2.5 text-soft">
        <li><Note state="good">Your videos, your voice and the avatar stay on this computer.</Note></li>
        <li><Note state="good">Every finished video says that it was made with AI. This cannot be switched off.</Note></li>
        <li><Note state="good">You can delete the avatar with everything in it at any time.</Note></li>
      </ul>
      {error && <Note state="bad">{error}</Note>}
      <div className="flex gap-2"><Button disabled={!agreed} busy={busy} onClick={create}>I agree</Button>{back("name")}</div>
    </Question>
  );
}
