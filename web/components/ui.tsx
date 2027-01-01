"use client";

import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { clsx, type ClassValue } from "clsx";
import { Check, CircleAlert, LoaderCircle, TriangleAlert } from "lucide-react";
import { twMerge } from "tailwind-merge";

export const cn = (...names: ClassValue[]) => twMerge(clsx(names));

const button = cva(
  "inline-flex shrink-0 select-none items-center justify-center gap-2 rounded-control font-medium transition-[background-color,border-color,color,transform,opacity] duration-100 active:scale-[0.98] disabled:pointer-events-none disabled:opacity-45 motion-reduce:active:scale-100 [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      look: {
        main: "bg-ink text-wall hover:opacity-88",
        plain: "border border-line bg-paper text-ink hover:bg-hover",
        quiet: "text-soft hover:bg-hover hover:text-ink",
        danger: "border border-line bg-paper text-bad hover:bg-hover",
      },
      size: { normal: "h-11 px-5 text-sm", small: "h-9 px-3.5 text-sm", icon: "size-11" },
    },
    defaultVariants: { look: "main", size: "normal" },
  },
);

type ButtonProps = React.ComponentProps<"button"> & VariantProps<typeof button> & { asChild?: boolean; busy?: boolean };

export function Button({ look, size, asChild, busy, className, children, disabled, ...rest }: ButtonProps) {
  const classes = cn(button({ look, size }), className);
  if (asChild) return <Slot className={classes} {...rest}>{children}</Slot>;
  return (
    <button type="button" className={classes} disabled={disabled || busy} aria-busy={busy || undefined} {...rest}>
      {busy && <LoaderCircle className="animate-spin" aria-hidden />}
      {children}
    </button>
  );
}

/** One answer to a question. Used in a group of radio buttons, so arrow keys work. */
export function Answer({ name, value, checked, onPick, title, text, aside }: {
  name: string; value: string; checked: boolean; onPick: () => void; title: string; text?: React.ReactNode; aside?: React.ReactNode;
}) {
  return (
    <label className={cn(
      "flex cursor-pointer items-start gap-3.5 rounded-control border bg-paper px-4 py-3.5 transition-colors has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink",
      checked ? "border-ink" : "border-line hover:bg-hover",
    )}>
      <input type="radio" name={name} value={value} checked={checked} onChange={onPick} className="sr-only" />
      <span aria-hidden className={cn("mt-0.5 grid size-5 shrink-0 place-items-center rounded-full border transition-colors", checked ? "border-ink bg-ink text-wall" : "border-soft")}>
        {checked && <Check className="size-3.5" strokeWidth={3} />}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block font-medium">{title}</span>
        {text && <span className="mt-0.5 block text-soft">{text}</span>}
      </span>
      {aside && <span className="shrink-0 text-soft tabular-nums">{aside}</span>}
    </label>
  );
}

export function Suggestion({ children, onClick }: { children: React.ReactNode; onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} className="h-9 rounded-control border border-line bg-paper px-3.5 text-sm transition-[background-color,transform] duration-100 hover:bg-hover active:scale-[0.98]">
      {children}
    </button>
  );
}

export function Field({ label, hint, ...rest }: React.ComponentProps<"input"> & { label: string; hint?: string }) {
  return (
    <label className="block">
      <span className="font-medium">{label}</span>
      <input {...rest} className="mt-2 block h-12 w-full rounded-control border border-line bg-paper px-4 text-base placeholder:text-soft focus-visible:border-ink" />
      {hint && <span className="mt-2 block text-soft">{hint}</span>}
    </label>
  );
}

const marks = { good: { icon: Check, color: "text-good" }, warn: { icon: TriangleAlert, color: "text-warn" }, bad: { icon: CircleAlert, color: "text-bad" } };

export function Mark({ state, className }: { state: "good" | "warn" | "bad"; className?: string }) {
  const { icon: Icon, color } = marks[state];
  return <Icon className={cn("size-4 shrink-0", color, className)} aria-hidden strokeWidth={2.25} />;
}

/** A message with an icon. `bad` ones are read out at once. */
export function Note({ state, children, className }: { state: "good" | "warn" | "bad"; children: React.ReactNode; className?: string }) {
  return (
    <p role={state === "bad" ? "alert" : undefined} className={cn("flex items-start gap-2.5", className)}>
      <Mark state={state} className="mt-0.5" />
      <span className="min-w-0">{children}</span>
    </p>
  );
}

export const Skeleton = ({ className }: { className?: string }) => <div aria-hidden className={cn("waiting rounded-control bg-hover", className)} />;
