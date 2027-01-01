"use client";

import { useEffect, useRef, useState } from "react";
import { Button, Note } from "./ui";

/** Asks once before something is deleted. The browser's own dialog keeps the focus inside and closes with Escape. */
export function Confirm({ open, title, text, yes, onYes, onClose }: {
  open: boolean; title: string; text: string; yes: string; onYes: () => Promise<unknown>; onClose: () => void;
}) {
  const box = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (open && !box.current?.open) { setError(null); box.current?.showModal(); }
    if (!open && box.current?.open) box.current.close();
  }, [open]);
  const go = async () => {
    setBusy(true);
    setError(null);
    try { await onYes(); onClose(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <dialog ref={box} onClose={onClose} aria-labelledby="confirm-title"
      className="arrive m-auto w-[min(92vw,26rem)] overscroll-contain rounded-screen border border-line bg-paper p-6 text-ink backdrop:bg-black/50">
      <h2 id="confirm-title" className="text-lg">{title}</h2>
      <p className="mt-2 text-soft">{text}</p>
      {error && <Note state="bad" className="mt-4">{error}</Note>}
      <div className="mt-6 flex flex-wrap justify-end gap-2">
        <Button look="plain" onClick={onClose} autoFocus>Keep it</Button>
        <Button className="bg-bad text-paper" busy={busy} onClick={go}>{yes}</Button>
      </div>
    </dialog>
  );
}
