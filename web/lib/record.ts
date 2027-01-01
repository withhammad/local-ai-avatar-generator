"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type Recorder = {
  ready: boolean; on: boolean; seconds: number; level: number; error: string | null; stream: MediaStream | null;
  open: () => Promise<void>; start: () => void; stop: () => void; close: () => void;
};

const SOUND = ["audio/webm;codecs=opus", "audio/mp4"];
const PICTURE = ["video/mp4;codecs=avc1.640028,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm"];

/** Records from the camera or the microphone in the browser. What it records goes to the local service and nowhere else. */
export function useRecorder(kind: "sound" | "video", onFile: (file: File) => void): Recorder {
  const [stream, setStream] = useState<MediaStream | null>(null), [on, setOn] = useState(false), [seconds, setSeconds] = useState(0);
  const [level, setLevel] = useState(0), [error, setError] = useState<string | null>(null);
  const now = useRef<{ stream: MediaStream; sound: AudioContext; tick: ReturnType<typeof setInterval>; recorder: MediaRecorder | null; began: number } | null>(null);
  const give = useRef(onFile);
  give.current = onFile;

  const stop = useCallback(() => {
    const run = now.current;
    if (run?.recorder && run.recorder.state !== "inactive") run.recorder.stop();
    if (run) run.recorder = null;
    setOn(false);
    setSeconds(0);
  }, []);

  const close = useCallback(() => {
    stop();
    const run = now.current;
    now.current = null;
    if (!run) return;
    clearInterval(run.tick);
    run.stream.getTracks().forEach((t) => t.stop());
    void run.sound.close();
    setStream(null);
    setLevel(0);
  }, [stop]);

  const open = useCallback(async () => {
    setError(null);
    if (now.current) return;
    try {
      // the clean sound of the room: echo and noise filters change a voice, and the avatar would learn the filter
      const audio = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
      const found = await navigator.mediaDevices.getUserMedia({
        audio, video: kind === "video" ? { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } } : false,
      });
      const sound = new AudioContext(), meter = sound.createAnalyser(), wave = new Float32Array(1024);
      sound.createMediaStreamSource(found).connect(meter);
      const tick = setInterval(() => {
        meter.getFloatTimeDomainData(wave);
        const loud = Math.sqrt(wave.reduce((a, b) => a + b * b, 0) / wave.length);
        setLevel(Math.min(1, Math.max(0, (20 * Math.log10(loud + 1e-6) + 55) / 50)));
        if (now.current?.recorder) setSeconds((performance.now() - now.current.began) / 1000);
      }, 100);
      now.current = { stream: found, sound, tick, recorder: null, began: 0 };
      setStream(found);
    } catch {
      setError(kind === "video" ? "The camera could not be used. Allow the camera and the microphone in the browser, then try again."
        : "The microphone could not be used. Allow it in the browser, then try again.");
    }
  }, [kind]);

  const start = useCallback(() => {
    const run = now.current;
    if (!run || run.recorder) return;
    const mimeType = (kind === "video" ? PICTURE : SOUND).find((t) => MediaRecorder.isTypeSupported(t)), parts: Blob[] = [];
    const recorder = new MediaRecorder(run.stream, { mimeType, audioBitsPerSecond: 256_000, ...(kind === "video" ? { videoBitsPerSecond: 16_000_000 } : {}) });
    recorder.ondataavailable = (e) => parts.push(e.data);
    recorder.onstop = () => {
      const type = recorder.mimeType, mp4 = type.includes("mp4"), time = new Date().toTimeString().slice(0, 8).replaceAll(":", ".");
      give.current(new File(parts, `${kind === "video" ? "Filmed" : "Recorded"} ${time}.${mp4 ? (kind === "video" ? "mp4" : "m4a") : "webm"}`, { type }));
    };
    recorder.start(1000);
    run.recorder = recorder;
    run.began = performance.now();
    setOn(true);
  }, [kind]);

  useEffect(() => close, [close]);
  return { ready: !!stream, on, seconds, level, error, stream, open, start, stop, close };
}
