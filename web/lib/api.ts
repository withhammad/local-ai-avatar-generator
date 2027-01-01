/** What the local service sends. Kept next to second_take/api.py: change both together. */
export type JobState = "waiting" | "running" | "stopping" | "stopped" | "failed" | "done";
export type Stage = { id: string; title: string; seconds: number; done: number };
export type Job = {
  id: string; kind: "train" | "voice" | "video" | "bigger" | "model"; avatar: string | null; look: string | null; video: string | null; state: JobState; progress: number;
  stages: Stage[]; stage: string | null; left_seconds: number | null; note: string | null; error: string | null;
  created: number; started: number | null; ended: number | null; params: { quality?: Quality; model?: string };
};
export type Quality = "quick" | "good" | "best";
export type Report = {
  errors: string[]; warnings: string[]; seconds: number; speech: number; width?: number; height?: number; fps?: number; face?: number;
  poster?: boolean; look?: number[] | null;
};
export type Clip = { id: string; role: "video" | "voice"; name: string; report: Report | null; poster: string | null };
export type Trained = { steps?: number; quality?: Quality; minutes?: number; lips?: number; seconds?: number };
export type Consent = { who: "me" | "other"; person: string; text: string; at: number };
/** One set of clothes in one room, with a trained face of its own. */
export type Look = {
  id: string; avatar: string; name: string; created: number; step: "videos" | "voice" | "training" | "ready"; trained: Trained; seconds: number; wide: boolean;
  linked: { folder: string; motion: string | null; steps: number; minutes: number; width: number; height: number } | null;
  job: Job | null; checking: boolean; poster: string | null;
};
export type LookFull = Look & {
  clips: Clip[]; enough: boolean; min_seconds: number; voice_ready: boolean; estimates: Record<Quality, number>; estimate_known: boolean; steps: Record<Quality, number>;
};
/** One person: one voice, one or more looks. */
export type AvatarOf<L extends Look> = {
  id: string; name: string; created: number; consent: Consent; voice_mode: "videos" | "recording" | "linked";
  voice: { ready: boolean; kind: "trained" | "copied" | null; minutes: number | null; linked: string | null }; voice_job: Job | null;
  speech: number; speech_enough: boolean; speech_trains: boolean; recordings: Clip[]; ready: boolean; looks: L[]; checking: boolean; poster: string | null;
};
export type Avatar = AvatarOf<Look>;
export type AvatarFull = AvatarOf<LookFull>;
export type Found = {
  voices: { file: string; name: string }[];
  faces: { folder: string; name: string; videos: number; minutes: number; width: number; height: number; motion: boolean; picture: string }[];
};
export type Options = { movement: "calm" | "natural"; shape: "filmed" | "upright"; polish: boolean };
export type VideoResult = {
  seconds: number; width: number; height: number; words: number; wrong_words: number; heard?: string; lips?: number; late?: number;
  judge?: { confidence: number; late: number } | null; joins?: { at: number; apart: number; visible: boolean }[]; made_in: number;
  big?: { width: number; height: number; made_in: number };
};
export type Video = {
  id: string; avatar: string; avatar_name: string; look: string | null; look_name: string; title: string; script: string; options: Options; created: number;
  result: VideoResult | null; job: Job | null; file: string | null; file_4k: string | null; poster: string | null; can_4k: boolean; seconds_4k: number | null;
};
export type State = {
  name: string; version: string; now: number; avatars: Avatar[]; videos: Video[]; busy: Job | null; waiting: Job[]; models_missing: string[];
  consent_text: string; trained_folders: string[];
};
export type Check = { id: string; title: string; state: "good" | "warn" | "bad"; text: string; fix: string | null; command: string | null };
export type Model = {
  id: string; title: string; job: string; author: string; licence: string; page: string; size: number; needed: boolean; ready: boolean;
  note: string; linked: boolean;
};
export type Computer = { ready: boolean; checks: Check[]; device: string; chip: string; memory: number; models: Model[] };

export class Refused extends Error {}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let answer: Response;
  try {
    answer = await fetch(`/api/${path}`, {
      method, cache: "no-store", ...(body === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    });
  } catch {
    throw new Refused("The app is not running. Start it again, then reload this page.");
  }
  const data = await answer.json().catch(() => null);
  if (!answer.ok) throw new Refused(typeof data?.detail === "string" ? data.detail : "That did not work. Please check what you typed.");
  return data as T;
}

export const get = <T,>(path: string) => call<T>("GET", path);
export const post = <T,>(path: string, body: unknown = {}) => call<T>("POST", path, body);
export const patch = <T,>(path: string, body: unknown) => call<T>("PATCH", path, body);
export const remove = <T,>(path: string) => call<T>("DELETE", path);

/** Send one file with progress (fetch cannot report it). */
export function upload(path: string, file: File, fields: Record<string, string>, progress: (share: number) => void): Promise<Clip> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const [name, value] of Object.entries(fields)) form.append(name, value);
    form.append("file", file);
    const request = new XMLHttpRequest();
    request.open("POST", `/api/${path}`);
    request.upload.onprogress = (e) => e.lengthComputable && progress(e.loaded / e.total);
    request.onerror = () => reject(new Refused("The app is not running. Start it again, then reload this page."));
    request.onload = () => {
      const data = JSON.parse(request.responseText || "null");
      if (request.status < 300) resolve(data);
      else reject(new Refused(typeof data?.detail === "string" ? data.detail : "This file could not be added."));
    };
    request.send(form);
  });
}
