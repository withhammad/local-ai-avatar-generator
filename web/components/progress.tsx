"use client";

import NumberFlow from "@number-flow/react";
import { Check, Pause, Play } from "lucide-react";
import { useState } from "react";
import { post, type Job } from "@/lib/api";
import { about } from "@/lib/format";
import { useLive } from "@/lib/live";
import { Button, cn, Note } from "./ui";

export const working = (job: Job | null | undefined) => !!job && ["waiting", "running", "stopping"].includes(job.state);

/** The few words that stand on the monitor while a job is open. */
export const onScreen = (job: Job, step?: string) =>
  ({ waiting: "Waiting", running: step, stopping: "Saving", stopped: "Paused", failed: "Problem", done: null })[job.state] ?? null;

/** The steps of one job with the real progress of each, and the time that is left. */
export function Progress({ job, color, stopped, also }: { job: Job; color: string; stopped: string; also?: React.ReactNode }) {
  const { state, refresh } = useLive();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const act = async (what: "stop" | "resume") => {
    setBusy(true);
    setError(null);
    try { await post(`jobs/${job.id}/${what}`); await refresh(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const now = job.stages.findIndex((s) => s.id === job.stage), live = job.state === "running" || job.state === "stopping";
  return (
    <div className="space-y-6">
      <p className="text-soft" aria-live="polite">
        {job.state === "waiting" ? (state?.busy && state.busy.id !== job.id ? "Waiting until the other job is finished." : "Starting…")
          : job.state === "stopping" ? "Saving your progress, then stopping."
          : job.state === "stopped" ? stopped
          : job.state === "failed" ? "It stopped at the step below. Finished steps are kept."
          : job.left_seconds == null ? "Working…" : <><span className="font-medium text-ink">{about(job.left_seconds).replace(/^./, (c) => c.toUpperCase())}</span> left. You can close this page, but leave the app running.</>}
      </p>
      {job.error && <Note state="bad" className="rounded-control border border-line bg-paper px-4 py-3">{job.error}</Note>}
      {job.stages.length > 0 && (
        <ol className="divide-y divide-line border-y border-line">
          {job.stages.map((stage, i) => {
            const done = stage.done >= 1 && (i < now || job.state === "done"), current = i === now && !done;
            return (
              <li key={stage.id} className="py-3" aria-current={current ? "step" : undefined}>
                <div className="flex items-center gap-3">
                  <span aria-hidden className={cn("grid size-5 shrink-0 place-items-center", done ? "text-good" : "text-soft")}>
                    {done ? <Check className="size-4" strokeWidth={2.5} /> : <span className={cn("size-2.5", current ? color : "bg-line", current && live && "waiting")} />}
                  </span>
                  <span className={cn("flex-1", current ? "font-medium" : "text-soft")}>{stage.title}{done && <span className="sr-only">, done</span>}</span>
                  <span className="text-soft tabular-nums">
                    {done ? "" : current ? <NumberFlow value={Math.floor(stage.done * 100)} suffix="%" className="text-ink" /> : stage.seconds >= 50 ? about(stage.seconds).replace("about ", "") : "short"}
                  </span>
                </div>
                {current && (
                  <div aria-hidden className="ml-8 mt-2.5 h-1.5 overflow-hidden bg-line">
                    <div className={cn("h-full origin-left transition-transform duration-300", color)} style={{ transform: `scaleX(${stage.done})` }} />
                  </div>
                )}
                {current && job.note && job.state === "running" && <p className="ml-8 mt-2 text-soft">{job.note}</p>}
              </li>
            );
          })}
        </ol>
      )}
      {error && <Note state="bad">{error}</Note>}
      {(job.state === "running" || job.state === "waiting") && <Button look="plain" busy={busy} onClick={() => act("stop")}><Pause aria-hidden />Stop for now</Button>}
      {job.state === "stopping" && <Button look="plain" busy>Saving</Button>}
      {(job.state === "stopped" || job.state === "failed") && (
        <div className="flex flex-wrap gap-2">
          <Button busy={busy} onClick={() => act("resume")}><Play aria-hidden />{job.state === "failed" ? "Try again" : "Go on"}</Button>
          {also}
        </div>
      )}
    </div>
  );
}
