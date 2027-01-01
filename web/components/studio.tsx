"use client";

import { ArrowRight } from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import type { AvatarFull, Computer, Found, State } from "@/lib/api";
import { useAsk, useLive } from "@/lib/live";
import { useRecorder } from "@/lib/record";
import { StepBars, STEPS, type StepId } from "./bars";
import { Home } from "./home";
import { Desk, Monitor, Question } from "./monitor";
import { Agree } from "./steps/agree";
import { LooksMonitor, NewLook, Trained } from "./steps/look";
import { Script, ScriptMonitor, type Draft } from "./steps/script";
import { Train, TrainMonitor } from "./steps/train";
import { VideoDetails, VideoMonitor } from "./steps/video";
import { useSending, Videos, VideosMonitor } from "./steps/videos";
import { CameraMonitor, useCoach } from "./steps/camera";
import { Voice, VoiceMonitor } from "./steps/voice";
import { Button, Note, Skeleton } from "./ui";

export function Studio() {
  const { state } = useLive();
  const query = useSearchParams(), router = useRouter();
  const id = query.get("a");
  if (!state) return <Waiting />;
  if (id === "new") return <New onDone={(made) => router.replace(`/?a=${made}&step=videos`)} />;
  if (id) return <Flow key={`${id} ${query.get("from") ?? ""}`} id={id} />;
  return state.avatars.length ? <Home state={state} /> : <Welcome />;
}

/** The first bar rises with every answer. */
function New({ onDone }: { onDone: (id: string) => void }) {
  const [part, setPart] = useState(0);
  return (
    <Desk monitor={<Monitor done={0} part={part} label="Six bars. One lights up for every finished step." />} bars={<StepBars now="agree" done={0} open={() => false} onPick={() => {}} />}>
      <Agree onPart={setPart} onDone={(a) => onDone(a.id)} />
    </Desk>
  );
}

export function Waiting() {
  return (
    <Desk monitor={<Skeleton className="h-[42svh] rounded-screen lg:h-[min(66svh,720px)]" />}>
      <div className="space-y-4"><Skeleton className="h-9 w-4/5" /><Skeleton className="h-5 w-full" /><Skeleton className="h-5 w-2/3" /><Skeleton className="h-11 w-44" /></div>
    </Desk>
  );
}

/** The first thing anyone sees: the lit test picture, and what the six bars stand for. */
function Welcome() {
  const { data: computer } = useAsk<Computer>("computer");
  const problems = computer?.checks.filter((c) => c.state === "bad") ?? [], parts = computer?.models.filter((m) => m.needed && !m.ready).length ?? 0;
  return (
    <Desk monitor={
      <Monitor done={6} label="The six steps: agree, videos, voice, train, script, video" bottom={
        <ol className="-mx-4 -mb-4 grid grid-cols-6 sm:-mx-5 sm:-mb-5">
          {STEPS.map((step) => <li key={step.id} className="bg-black/80 py-3 text-center font-screen text-[0.6875rem] uppercase sm:text-sm">{step.title}</li>)}
        </ol>
      } />
    }>
      <Question title="Film yourself once. After that, just type.">
        <p className="text-base text-soft">Add a few minutes of video in which you talk. This computer learns your face, your mouth and your voice. Then you write a script, and your avatar says it.</p>
        <p className="text-base text-soft">Nothing is uploaded. There is no account and nothing to pay.</p>
        {!computer ? <Skeleton className="h-12" /> : problems.length ? (
          <Note state="bad">This computer is not ready: {problems.map((p) => p.title).join(", ")}. <Link href="/computer" className="underline">See what to do</Link></Note>
        ) : parts ? (
          <Note state="warn">{parts} {parts === 1 ? "part" : "parts"} of the app must be downloaded first. <Link href="/computer" className="underline">See what and from where</Link></Note>
        ) : (
          <Note state="good">This computer is ready: {computer.chip}, {computer.memory} GB. <Link href="/computer" className="text-soft underline">Details</Link></Note>
        )}
        <Button asChild><Link href="/?a=new">Make my avatar<ArrowRight aria-hidden /></Link></Button>
      </Question>
    </Desk>
  );
}

const DEFAULT: Draft = { script: "", options: { movement: "calm", shape: "upright", polish: false }, look: null };

/** The look to start a script with: the one that was not used for the longest time, so videos do not all look the same. */
function freshest(avatar: AvatarFull, state: State): string | null {
  const used = (id: string) => state.videos.find((v) => v.look === id)?.created ?? 0;
  return avatar.looks.filter((l) => l.step === "ready").sort((a, b) => used(a.id) - used(b.id))[0]?.id ?? null;
}

/** Takes one avatar through the steps. Where it is comes from the service, so closing the page loses nothing. */
function Flow({ id }: { id: string }) {
  const { state } = useLive();
  const query = useSearchParams(), router = useRouter();
  const { data: avatar, error } = useAsk<AvatarFull>(`avatars/${id}`);
  const [clip, setClip] = useState<string | null>(null), [found, setFound] = useState<Found | null>(null);
  const [draft, setDraft] = useState<Draft>(() => {
    const from = state?.videos.find((v) => v.id === query.get("from"));
    return from ? { script: from.script, options: from.options, look: from.look } : DEFAULT;
  });
  const asked = query.get("step") as StepId | null, wanted = query.get("l");
  const pick = (key?: string | null) => avatar?.looks.find((l) => l.id === key);
  const look = ((!asked || asked === "script") && pick(draft.look)) || pick(wanted) || pick(avatar && state && freshest(avatar, state)) || avatar?.looks.at(-1);
  const sound = useSending(id, "voice"), film = useSending(id, "video", look?.id);
  const recorder = useRecorder("sound", (file) => void sound.send([file])), camera = useRecorder("video", (file) => void film.send([file]));
  const tip = useCoach(camera);

  if (error) return (
    <Desk monitor={<Monitor done={0} label="No picture" />}>
      <Question title="This avatar is not here"><p className="text-soft">{error}</p><Button asChild><Link href="/">Back to the studio</Link></Button></Question>
    </Desk>
  );
  if (!avatar || !look || !state) return <Waiting />;
  const pictures = avatar.looks.filter((l) => l.poster).map((l) => ({ name: l.name, src: l.poster! }));
  if (wanted === "new") return (
    <Desk monitor={<LooksMonitor label={pictures.length ? "The looks you have" : "No look yet"} pictures={pictures} />}>
      <NewLook avatar={avatar} onMade={(made) => router.replace(`/?a=${id}&l=${made.id}&step=videos`)} />
    </Desk>
  );
  if (wanted === "trained") return (
    <Desk monitor={found?.faces.length ? <LooksMonitor label="Found in the folder" pictures={found.faces.map((f) => ({ name: f.name, src: f.picture }))} />
      : <LooksMonitor label={pictures.length ? "The looks you have" : "No look yet"} pictures={pictures} />}>
      <Trained avatar={avatar} onFound={setFound} onDone={(made) => router.replace(made ? `/?a=${id}&l=${made}&step=train` : `/?a=${id}&step=voice`)} />
    </Desk>
  );

  const videos = state.videos.filter((v) => v.avatar === id), video = videos.find((v) => v.id === query.get("v")) ?? null;
  const trained = !!look.trained.steps, filmed = look.enough || !!look.linked, heard = avatar.voice.ready;
  const done = !filmed ? 1 : !look.job && !trained && !heard ? 2 : !trained ? 3 : video?.result ? 6 : video ? 5 : 4;
  const natural: StepId = look.step === "videos" ? "videos" : look.step === "voice" ? "voice" : look.step === "training" ? "train" : "script";
  const open = (step: StepId) => ({
    agree: false, videos: !look.linked, voice: filmed || heard, train: filmed && look.voice_ready || trained, script: avatar.ready, video: videos.length > 0,
  })[step];
  const step = asked && open(asked) && (asked !== "video" || video || videos[0]) ? asked : natural;
  const go = (to: StepId, v?: string) => {
    recorder.close();
    camera.close();
    router.push(`/?a=${id}&l=${look.id}&step=${to}${v ? `&v=${v}` : ""}`);
    window.scrollTo({ top: 0 });
  };
  const shown = video ?? videos[0] ?? null;
  // the voice is settled as soon as the person goes on to the training
  const lit = step === "video" ? (shown?.result ? 6 : 5) : step === "train" ? Math.max(3, done) : done;
  const bars = <StepBars now={step} done={lit} open={open} onPick={(to) => go(to, to === "video" ? shown?.id : undefined)} />;

  if (step === "videos") return (
    <Desk monitor={camera.ready ? <CameraMonitor camera={camera} tip={tip} /> : <VideosMonitor look={look} chosen={clip} />} bars={bars}>
      <Videos avatar={avatar} look={look} camera={camera} tip={tip} film={film} chosen={clip} onChoose={setClip} onNext={() => go(heard ? "train" : "voice")} />
    </Desk>
  );
  if (step === "voice") return (
    <Desk monitor={<VoiceMonitor avatar={avatar} recorder={recorder} />} bars={bars}>
      <Voice avatar={avatar} recorder={recorder} sending={sound} next={trained ? "Write a script" : "Continue"} onNext={() => go(trained ? "script" : filmed ? "train" : "videos")} />
    </Desk>
  );
  if (step === "train") return <Desk monitor={<TrainMonitor look={look} done={lit} />} bars={bars}><Train avatar={avatar} look={look} onNext={() => { setDraft({ ...draft, look: look.id }); go(heard ? "script" : "voice"); }} /></Desk>;
  if (step === "video" && shown) return (
    <Desk monitor={<VideoMonitor video={shown} still={avatar.looks.find((l) => l.id === shown.look)?.poster ?? avatar.poster} done={5} />} bars={bars}>
      <VideoDetails video={shown} onGone={() => go("script")} again={<Button look="plain" size="small" onClick={() => { setDraft({ ...draft, script: shown.script, look: shown.look }); go("script"); }}>Other words</Button>} />
    </Desk>
  );
  const speaking = look.step === "ready" ? look : avatar.looks.find((l) => l.step === "ready") ?? look;
  return (
    <Desk monitor={<ScriptMonitor avatar={avatar} look={speaking} draft={draft} />} bars={bars}>
      <Script avatar={avatar} look={speaking} draft={draft} onDraft={setDraft} onMade={(v) => { setDraft({ ...DEFAULT, options: draft.options }); go("video", v.id); }} />
    </Desk>
  );
}
