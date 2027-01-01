"use client";

import { Monitor as Screen, Moon, Sun } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Toaster } from "sonner";
import { about } from "@/lib/format";
import { useLive } from "@/lib/live";
import { Logo } from "./bars";
import { cn, Note } from "./ui";

const PAGES = [{ href: "/", title: "Studio" }, { href: "/videos", title: "Videos" }, { href: "/computer", title: "This computer" }];

export function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname().replace(/\/$/, "") || "/";
  const { state, offline } = useLive();
  return (
    <div className="flex min-h-svh flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:z-20 focus:rounded-control focus:bg-ink focus:px-4 focus:py-2 focus:text-wall">Skip to content</a>
      <header className="mx-auto flex w-full max-w-[1480px] flex-wrap items-center gap-x-8 gap-y-1 px-4 pt-3 sm:px-6 lg:px-10">
        <Link href="/" className="flex h-11 items-center gap-3 rounded-control text-base font-semibold tracking-tight">
          <Logo className="h-6 w-auto" />
          {state?.name ?? "Second Take"}
        </Link>
        <nav aria-label="Main" className="order-3 -mx-3 flex max-sm:w-full sm:order-none sm:mx-0">
          {PAGES.map((page) => (
            <Link key={page.href} href={page.href} aria-current={path === page.href ? "page" : undefined}
              className={cn("flex h-11 items-center rounded-control px-3 transition-colors hover:text-ink", path === page.href ? "font-semibold text-ink" : "text-soft")}>
              {page.title}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <Busy />
          <Theme />
        </div>
      </header>
      {offline && (
        <div className="mx-auto w-full max-w-[1480px] px-4 pt-3 sm:px-6 lg:px-10">
          <Note state="bad" className="rounded-control border border-line bg-paper px-4 py-3">The app is not running. Start it again. This page comes back by itself.</Note>
        </div>
      )}
      <main id="main" tabIndex={-1} className="flex-1 outline-none">{children}</main>
      <Toaster position="bottom-center" theme="system" toastOptions={{ className: "!rounded-[10px] !border-line !bg-paper !text-ink !font-sans !text-sm" }} />
    </div>
  );
}

/** What the computer is working on, on every page. */
function Busy() {
  const { state } = useLive();
  const job = state?.busy;
  if (!job || !state) return null;
  const [word, href] = {
    video: ["Making a video", `/videos?v=${job.video}`], bigger: ["Making 4K", `/videos?v=${job.video}`], train: [job.stages.length === 1 ? "Trying it" : "Training", `/?a=${job.avatar}&l=${job.look}&step=train`],
    voice: ["Learning a voice", `/?a=${job.avatar}&step=voice`], model: ["Downloading", "/computer"],
  }[job.kind];
  return (
    <Link href={href} className="flex h-9 items-center gap-2.5 rounded-control border border-line bg-paper px-3 text-sm tabular-nums transition-colors hover:bg-hover">
      <span aria-hidden className="relative h-1.5 w-10 overflow-hidden bg-line"><span className="absolute inset-0 origin-left bg-ink" style={{ transform: `scaleX(${job.progress})` }} /></span>
      <span className="max-sm:sr-only">{word}</span>
      <span>{Math.floor(job.progress * 100)}%</span>
      {job.left_seconds != null && <span className="text-soft max-md:hidden">{about(job.left_seconds)} left</span>}
    </Link>
  );
}

const THEMES = [{ id: "system", title: "Same as this computer", icon: Screen }, { id: "light", title: "Light", icon: Sun }, { id: "dark", title: "Dark", icon: Moon }] as const;

function Theme() {
  const [theme, setTheme] = useState<string | null>(null);
  useEffect(() => setTheme(localStorage.getItem("theme") ?? "system"), []);
  useEffect(() => {
    if (!theme) return;
    const dark = matchMedia("(prefers-color-scheme: dark)");
    const apply = () => document.documentElement.classList.toggle("dark", theme === "dark" || (theme === "system" && dark.matches));
    localStorage.setItem("theme", theme);
    apply();
    dark.addEventListener("change", apply);
    return () => dark.removeEventListener("change", apply);
  }, [theme]);
  const index = Math.max(0, THEMES.findIndex((t) => t.id === theme)), { icon: Icon, title } = THEMES[index];
  return (
    <button type="button" aria-label={`Colours: ${title}. Change`} title={`Colours: ${title}`} onClick={() => setTheme(THEMES[(index + 1) % 3].id)}
      className="grid size-11 place-items-center rounded-control text-soft transition-colors hover:bg-hover hover:text-ink">
      <Icon className="size-[18px]" aria-hidden />
    </button>
  );
}
