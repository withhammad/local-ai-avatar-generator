"use client";

import { Check, Copy, Download, ExternalLink, RefreshCw } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { get, post, type Computer as Info, type Job, type Model } from "@/lib/api";
import { size } from "@/lib/format";
import { useAsk, useLive } from "@/lib/live";
import { Progress, working } from "./progress";
import { Button, Mark, Note, Skeleton } from "./ui";

export function Computer() {
  const { data, error, reload } = useAsk<Info>("computer");
  const { data: jobs } = useAsk<Job[]>("models/jobs");
  const [busy, setBusy] = useState(false);
  const again = async () => { setBusy(true); await get("computer").catch(() => null); await reload(); setBusy(false); };
  const needed = data?.models.filter((m) => m.needed) ?? [], extra = data?.models.filter((m) => !m.needed) ?? [];
  const lacking = needed.filter((m) => !m.ready), total = lacking.reduce((sum, m) => sum + m.size, 0);
  return (
    <div className="mx-auto grid w-full max-w-[1480px] gap-x-16 gap-y-12 px-4 pb-16 pt-6 sm:px-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.35fr)] lg:px-10 lg:pt-10">
      <section aria-labelledby="checks">
        <h1 id="checks" className="text-xl">{!data ? "Checking this computer" : data.ready ? "This computer is ready" : "This computer is not ready yet"}</h1>
        {error && <Note state="bad" className="mt-4">{error}</Note>}
        {!data ? <div className="mt-6 space-y-3">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-12" />)}</div> : (
          <>
            <ul className="mt-5 divide-y divide-line border-y border-line">
              {data.checks.map((c) => (
                <li key={c.id} className="flex items-start gap-3 py-3.5">
                  <Mark state={c.state} className="mt-0.5" />
                  <div className="min-w-0 flex-1">
                    <p><span className="font-medium">{c.title}</span><span className="sr-only">: {c.state === "good" ? "good" : c.state === "warn" ? "could be better" : "a problem"}</span></p>
                    <p className="text-soft">{c.text}</p>
                    {c.fix && <p className="mt-1">{c.fix}</p>}
                    {c.command && <Command text={c.command} />}
                  </div>
                </li>
              ))}
            </ul>
            <Button look="plain" className="mt-5" busy={busy} onClick={again}>{!busy && <RefreshCw aria-hidden />}Check again</Button>
          </>
        )}
        <div className="mt-12 max-w-prose space-y-3 text-soft">
          <h2 className="text-lg text-ink">What stays here, and what is labelled</h2>
          <p>Your videos, recordings, avatars and finished videos are kept in one folder on this computer. The app answers only to this computer’s own browser. It goes online for one thing only: when you press Download for one of the parts on this page.</p>
          <p>Every finished video has “Made with AI” in the picture and the same note inside the file. There is no switch for it.</p>
        </div>
      </section>
      <section aria-labelledby="parts">
        <h2 id="parts" className="text-xl">The parts it is made of</h2>
        <p className="mt-3 max-w-prose text-soft">These models were made by other people, who share them freely. The app downloads each one from its authors and checks that it arrived complete.</p>
        {lacking.length > 0 && <Note state="warn" className="mt-4">{size(total)} still to download.</Note>}
        {!data ? <div className="mt-6 space-y-3">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-20" />)}</div> : (
          <>
            <Parts models={needed} jobs={jobs ?? []} />
            {extra.length > 0 && <><h3 className="mt-10 text-lg">Extras, only if you want them</h3><Parts models={extra} jobs={jobs ?? []} /></>}
          </>
        )}
      </section>
    </div>
  );
}

function Command({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  const copy = async () => { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500); };
  return (
    <div className="mt-2 flex items-center gap-2 rounded-control border border-line bg-paper py-1 pl-3.5 pr-1">
      <code className="min-w-0 flex-1 overflow-x-auto font-mono text-xs">{text}</code>
      <Button look="quiet" size="small" onClick={copy}>{done ? <Check aria-hidden /> : <Copy aria-hidden />}{done ? "Copied" : "Copy"}</Button>
    </div>
  );
}

function Parts({ models, jobs }: { models: Model[]; jobs: Job[] }) {
  const { refresh } = useLive();
  const [asked, setAsked] = useState<string | null>(null);
  const load = async (id: string) => {
    setAsked(id);
    try { await post(`models/${id}/download`); await refresh(); } catch (e) { toast.error((e as Error).message); } finally { setAsked(null); }
  };
  return (
    <ul className="mt-5 divide-y divide-line border-y border-line">
      {models.map((m) => {
        const job = jobs.find((j) => j.params.model === m.id), active = job && !m.ready && job.state !== "done";
        return (
          <li key={m.id} className="py-4">
            <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
              <div className="min-w-0 flex-1 basis-72">
                <p className="font-medium">{m.title}</p>
                <p className="text-soft">{m.job}</p>
                <p className="mt-1 text-soft">{m.author}. {m.licence}. <a href={m.page} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 underline hover:text-ink">Source<ExternalLink className="size-3.5" aria-hidden /><span className="sr-only"> of {m.title}, opens in a new tab</span></a></p>
                {m.note && <p className="mt-1 text-soft">{m.note}</p>}
              </div>
              <div className="flex items-center gap-3">
                <span className="text-soft tabular-nums">{size(m.size)}</span>
                {m.ready ? <span className="flex items-center gap-1.5 text-good"><Check className="size-4" strokeWidth={2.5} aria-hidden />Here</span>
                  : !active && <Button look="plain" size="small" busy={asked === m.id} onClick={() => load(m.id)}>{asked !== m.id && <Download aria-hidden />}Download</Button>}
              </div>
            </div>
            {active && job && (working(job) || job.error || job.state === "stopped") && <div className="mt-4"><Progress job={job} color="bg-ink" stopped="What was downloaded so far is kept." /></div>}
          </li>
        );
      })}
    </ul>
  );
}
