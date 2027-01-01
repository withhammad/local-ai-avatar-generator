"use client";

import { Check } from "lucide-react";
import { cn } from "./ui";

export const STEPS = [
  { id: "agree", title: "Agree" },
  { id: "videos", title: "Videos" },
  { id: "voice", title: "Voice" },
  { id: "train", title: "Train" },
  { id: "script", title: "Script" },
  { id: "video", title: "Video" },
] as const;
export type StepId = (typeof STEPS)[number]["id"];

const LIT = ["bg-bar-1", "bg-bar-2", "bg-bar-3", "bg-bar-4", "bg-bar-5", "bg-bar-6"];
/** The same bars as a black-and-white screen shows them: that is how a step looks before it is done. */
const DARK = ["bg-[oklch(0.40_0_0)]", "bg-[oklch(0.355_0_0)]", "bg-[oklch(0.32_0_0)]", "bg-[oklch(0.285_0_0)]", "bg-[oklch(0.25_0_0)]", "bg-[oklch(0.215_0_0)]"];

/** The test picture of the monitor: six bars, lit for every finished step. `part` is how far the next one has come (0 to 1). */
export function TestPicture({ done, part = 0 }: { done: number; part?: number }) {
  return (
    <div className="absolute inset-0 flex" aria-hidden>
      {STEPS.map((step, i) => (
        <div key={step.id} className={cn("relative h-full flex-1", DARK[i])}>
          {i < done && <div className={cn("light-up absolute inset-0", LIT[i])} style={{ animationDelay: `${i * 40}ms` }} />}
          {i === done && <div className={cn("absolute inset-0 origin-bottom transition-transform duration-300 motion-reduce:transition-none", LIT[i])} style={{ transform: `scaleY(${part})` }} />}
        </div>
      ))}
    </div>
  );
}

/** The six bars under the monitor: where you are, and the way back to a finished step. */
export function StepBars({ now, done, open, onPick }: { now: StepId; done: number; open: (id: StepId) => boolean; onPick: (id: StepId) => void }) {
  return (
    <nav aria-label="Steps">
      <ol className="grid grid-cols-6 gap-1 sm:gap-1.5">
        {STEPS.map((step, i) => {
          const finished = i < done, current = step.id === now, can = open(step.id) && !current;
          return (
            <li key={step.id}>
              <button type="button" disabled={!can && !current} aria-current={current ? "step" : undefined} onClick={() => can && onPick(step.id)}
                className={cn("group block w-full pb-1 text-left disabled:cursor-default", can && "cursor-pointer")}>
                <span aria-hidden className="relative block h-2.5 w-full overflow-hidden bg-line">
                  {finished && <span className={cn("light-up absolute inset-0", LIT[i])} />}
                  {current && !finished && <span className="absolute inset-0 bg-ink" />}
                </span>
                <span className={cn("mt-2 flex items-center gap-1 text-xs sm:text-sm", current ? "font-semibold text-ink" : can ? "text-soft group-hover:text-ink" : "text-soft")}>
                  {step.title}
                  {finished && <Check className="size-3.5 max-sm:hidden" strokeWidth={2.5} aria-hidden />}
                  {finished && <span className="sr-only">, done</span>}
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

/** The sign of the app: the six bars, twice, one a little ahead of the other. */
export function Logo({ className }: { className?: string }) {
  const colors = ["var(--bar-1)", "var(--bar-2)", "var(--bar-3)", "var(--bar-4)", "var(--bar-5)", "var(--bar-6)"];
  return (
    <svg viewBox="0 0 30 24" className={className} aria-hidden>
      {colors.map((c, i) => <rect key={`a${i}`} x={i * 4} y={0} width={4} height={17} fill={c} opacity={0.38} />)}
      <rect x={5} y={6} width={25} height={18} fill="var(--wall)" />
      {colors.map((c, i) => <rect key={`b${i}`} x={6 + i * 4} y={7} width={4} height={17} fill={c} />)}
    </svg>
  );
}
