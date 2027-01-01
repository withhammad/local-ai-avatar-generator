"use client";

import { Play } from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import type { Video } from "@/lib/api";
import { clock, day } from "@/lib/format";
import { useLive } from "@/lib/live";
import { stillOf } from "./home";
import { Desk, Monitor, Question } from "./monitor";
import { VideoDetails, VideoMonitor } from "./steps/video";
import { Waiting } from "./studio";
import { Button } from "./ui";

export function Library() {
  const { state } = useLive();
  const query = useSearchParams(), router = useRouter();
  if (!state) return <Waiting />;
  const ready = state.avatars.find((a) => a.ready), still = (v: Video) => stillOf(state, v);
  if (!state.videos.length) return (
    <Desk monitor={<Monitor done={ready ? 4 : 0} label="No video yet" />}>
      <Question title="No videos yet">
        <p className="text-soft">{ready ? "Your avatar is ready. Write a script and the finished video appears here." : "Finished videos appear here. First your avatar has to be trained."}</p>
        <Button asChild><Link href={ready ? `/?a=${ready.id}&step=script` : state.avatars[0] ? `/?a=${state.avatars[0].id}` : "/?a=new"}>{ready ? "Write a script" : state.avatars[0] ? "Go on" : "Make my avatar"}</Link></Button>
      </Question>
    </Desk>
  );
  const chosen = state.videos.find((v) => v.id === query.get("v"));
  return (
    <>
      {chosen && (
        <Desk monitor={<VideoMonitor video={chosen} still={still(chosen)} done={5} />}>
          <VideoDetails video={chosen} onGone={() => router.replace("/videos")} again={
            <Button asChild look="plain" size="small"><Link href={`/?a=${chosen.avatar}&step=script&from=${chosen.id}`}>Other words</Link></Button>} />
        </Desk>
      )}
      <section className="mx-auto w-full max-w-[1480px] px-4 pb-16 pt-6 sm:px-6 lg:px-10 lg:pt-10">
        {chosen ? <h2 className="text-lg">All videos</h2> : <h1 className="text-xl">Videos</h1>}
        <ul className="mt-5 grid grid-cols-2 gap-x-4 gap-y-8 sm:gap-x-6 md:grid-cols-3 xl:grid-cols-5">
          {state.videos.map((v) => <li key={v.id}><VideoCard video={v} still={still(v)} chosen={v.id === chosen?.id} /></li>)}
        </ul>
      </section>
    </>
  );
}

export function VideoCard({ video, still, chosen }: { video: Video; still: string | null; chosen?: boolean }) {
  const { result, job } = video;
  const words = job?.kind === "bigger" && job.state === "running" ? `Making it 4K, ${Math.floor(job.progress * 100)}%` : result ? [day(video.created), result.big && "4K"].filter(Boolean).join(", ") : job?.state === "running" ? `Being made, ${Math.floor(job.progress * 100)}%` : job?.state === "waiting" ? "Waiting" : job?.state === "failed" ? "Stopped with a problem" : "Paused";
  return (
    <Link href={`/videos?v=${video.id}`} aria-current={chosen ? "true" : undefined} className="group block rounded-control">
      <span className={`relative block aspect-square overflow-hidden rounded-control bg-screen text-white ${chosen ? "ring-2 ring-ink ring-offset-2 ring-offset-wall" : ""}`}>
        {(video.poster ?? still) && <img src={video.poster ?? still!} alt="" loading="lazy" className={`size-full object-contain ${result ? "" : "opacity-30"}`} />}
        {result && <span className="absolute left-2.5 top-2.5 grid size-9 place-items-center rounded-full bg-black/70 transition-transform group-hover:scale-105 motion-reduce:transform-none"><Play className="size-4 translate-x-px fill-current" aria-hidden /></span>}
        {result && <span className="absolute bottom-2.5 right-2.5 rounded-[4px] bg-black/70 px-1.5 py-0.5 font-screen text-xs">{clock(result.seconds)}</span>}
      </span>
      <span className="mt-2.5 line-clamp-2 font-medium">{video.title}</span>
      <span className="mt-0.5 block text-soft tabular-nums">{words}</span>
    </Link>
  );
}
