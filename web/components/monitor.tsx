"use client";

import { TestPicture } from "./bars";
import { cn } from "./ui";

/** The screen on the left of every step. It shows real things only; with nothing to show it shows the test picture. */
export function Monitor({ done, part, children, left, right, bottom, label }: {
  done: number; part?: number; children?: React.ReactNode; left?: React.ReactNode; right?: React.ReactNode; bottom?: React.ReactNode; label: string;
}) {
  const writes = left || right;
  return (
    <section aria-label={label} className="on-screen relative isolate h-[42svh] w-full overflow-hidden rounded-screen bg-screen text-white shadow-[0_18px_40px_-22px_oklch(0.2_0.02_260/0.55)] lg:h-[min(66svh,720px)]">
      {children ?? <TestPicture done={done} part={part} />}
      {writes && (
        <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-4 p-4 sm:p-5">
          <ScreenText>{left}</ScreenText>
          <ScreenText className="text-right">{right}</ScreenText>
        </div>
      )}
      {bottom && <div className="absolute inset-x-0 bottom-0 p-4 sm:p-5">{bottom}</div>}
    </section>
  );
}

/** What a camera writes on its own screen. */
export function ScreenText({ children, className }: { children?: React.ReactNode; className?: string }) {
  if (!children) return <span />;
  return <span className={cn("rounded-[4px] bg-black/70 px-2 py-1 font-screen text-xs uppercase leading-tight tracking-wide text-white", className)}>{children}</span>;
}

/** Monitor left, one question right. On a phone the monitor is on top. */
export function Desk({ monitor, bars, children }: { monitor: React.ReactNode; bars?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="mx-auto grid w-full max-w-[1480px] gap-x-12 gap-y-7 px-4 pb-16 pt-4 sm:px-6 lg:grid-cols-[minmax(0,1.35fr)_minmax(340px,1fr)] lg:px-10 lg:pt-8 xl:gap-x-16">
      <div className="min-w-0 space-y-5">{monitor}{bars}</div>
      <div className="min-w-0 max-w-xl lg:pt-2">{children}</div>
    </div>
  );
}

export function Question({ title, children, id }: { title: string; children: React.ReactNode; id?: string }) {
  return (
    <div key={id ?? title} className="arrive">
      <h1 className="text-xl">{title}</h1>
      <div className="mt-4 space-y-6">{children}</div>
    </div>
  );
}
