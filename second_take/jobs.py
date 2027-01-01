"""One heavy job at a time. Each job is a process of its own, so it can be stopped without touching the app.

The process prints lines that start with @@ and hold JSON: {"stages": [...]}, {"stage": id, "done": 0..1, "left": seconds},
{"note": text}, {"result": {...}}, {"error": text}. Everything else it prints goes to the job's log file."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config
from .engine import plan
from .store import Store

STOP_WAIT = 45          # seconds a job gets to save its work before it is ended


class Runner:
    def __init__(self, store: Store):
        self.store = store
        self._process: subprocess.Popen | None = None
        self._seen = (None, [])                          # how the running stage moved in the last 90 seconds
        self._current: str | None = None
        self._stopping: set[str] = set()
        self._wake, self._closed = threading.Condition(), False
        for job in store.all("select * from jobs where state = 'running'"):        # the app was closed in the middle
            store.update("jobs", job["id"], state="stopped", left_seconds=None, note="The app was closed. Press Go on to continue.")
        threading.Thread(target=self._loop, daemon=True).start()

    def log_file(self, job: str) -> Path:
        folder = config.data() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{job}.log"

    def add(self, kind: str, avatar=None, look=None, video=None, **params) -> dict:
        job = self.store.add("jobs", kind=kind, avatar=avatar, look=look, video=video, params=params, state="waiting")
        with self._wake:
            self._wake.notify()
        return job

    def resume(self, job: dict) -> None:
        self._stopping.discard(job["id"])
        self.store.update("jobs", job["id"], state="waiting", error=None, note=None, ended=None, left_seconds=None)
        with self._wake:
            self._wake.notify()

    def stop(self, job: dict) -> None:
        """Ask the job to save and stop. A waiting job simply leaves the queue."""
        if job["state"] == "waiting":
            self.store.update("jobs", job["id"], state="stopped", note="Stopped before it began.")
        elif job["id"] == self._current and self._process:
            self._stopping.add(job["id"])
            self.store.update("jobs", job["id"], state="stopping", note="Saving, then stopping.")
            threading.Thread(target=self._end, args=(self._process,), daemon=True).start()

    def _end(self, process: subprocess.Popen) -> None:
        for sign, wait in ((signal.SIGINT, STOP_WAIT), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            if process.poll() is not None:
                return
            try:
                if sign == signal.SIGINT:
                    process.send_signal(sign)            # the job itself saves its work and closes its helpers
                else:
                    os.killpg(process.pid, sign)         # only this job's own group: it was started with a new session
                process.wait(wait)
            except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
                continue

    def close(self) -> None:
        self._closed = True
        with self._wake:
            self._wake.notify()
        if self._process:
            self._end(self._process)

    def _loop(self) -> None:
        while not self._closed:
            job = self.store.one("select * from jobs where state = 'waiting' order by created limit 1")
            if not job:
                with self._wake:
                    self._wake.wait(2)
                continue
            try:
                self._run(job)
            except Exception as error:                   # the queue must go on whatever happens to one job
                self.store.update("jobs", job["id"], state="failed", ended=time.time(), error=f"The job could not start: {error}")

    def _run(self, job: dict) -> None:
        store, key = self.store, job["id"]
        begun = time.time()
        store.update("jobs", key, state="running", started=begun, error=None, note=None, stage=None)
        folder = config.data() / "jobs"
        folder.mkdir(parents=True, exist_ok=True)
        ticket = folder / f"{key}.json"
        ticket.write_text(json.dumps({"id": key, "kind": job["kind"], "avatar": job["avatar"], "look": job["look"], "video": job["video"],
                                      "params": job["params"], "context": self._context(job)}))
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1",
               "PYTHONUNBUFFERED": "1", "GLOG_minloglevel": "2", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}
        result, error = None, None
        with self.log_file(key).open("a") as log:
            log.write(f"\n== {time.strftime('%Y-%m-%d %H:%M:%S')} {job['kind']} ==\n")
            log.flush()
            self._process = subprocess.Popen([sys.executable, "-m", "second_take.engine.run", str(ticket)], cwd=config.ROOT,
                                             env=env, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)
            self._current = key
            if sys.platform == "darwin":                 # keep the Mac awake for exactly as long as this job lives
                subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(self._process.pid)])
            for line in self._process.stdout:
                if not line.startswith("@@"):
                    log.write(line)
                    log.flush()
                    continue
                try:
                    event = json.loads(line[2:])
                except json.JSONDecodeError:
                    continue
                result = event.get("result", result)
                error = event.get("error", error)
                self._event(key, event)
            code = self._process.wait()
            self._process.stdout.close()
        self._process, self._current = None, None
        worked = (job["worked"] or 0) + time.time() - begun                 # without the time it was paused
        store.update("jobs", key, worked=worked)
        if result is not None and "made_in" in result:
            result["made_in"] = round(worked)
        if code == 0 and result is not None:
            self._finish(job, result)
            store.update("jobs", key, state="done", ended=time.time(), progress=1, left_seconds=0, note=None)
        elif key in self._stopping or code in (130, -signal.SIGINT):
            self._stopping.discard(key)
            store.update("jobs", key, state="stopped", ended=time.time(), left_seconds=None, note="Stopped. Your progress is saved.")
        else:
            store.update("jobs", key, state="failed", ended=time.time(), left_seconds=None,
                         error=error or "This step ended unexpectedly. Press Try again. If it fails again, close other big programs first.")

    def _context(self, job: dict) -> dict:
        """What the job needs to know about the avatar and the video, so the engine never touches the database."""
        out = {}
        if job["avatar"]:
            out["avatar"] = self.store.get("avatars", job["avatar"])
            out["looks"] = self.store.all("select * from looks where avatar = ? order by created", job["avatar"])
            out["clips"] = self.store.all("select * from clips where avatar = ? order by created", job["avatar"])
        if job["video"]:
            out["video"] = video = self.store.get("videos", job["video"])
            out["before"] = [v["id"] for v in self.store.all("select id from videos where look = ? and created < ? order by created desc limit 3",
                                                             video["look"], video["created"])] if video else []
        return out

    def _event(self, key: str, event: dict) -> None:
        job = self.store.get("jobs", key)
        if job is None:
            return
        change = {}
        if "stages" in event:
            change["stages"] = event["stages"]
        if "stage" in event:
            stages = change.get("stages", job["stages"])
            before = [s for s in stages if s["id"] == event["stage"]]
            if before:
                index = stages.index(before[0])
                done = max(0.0, min(1.0, event.get("done", 0)))
                total = sum(s["seconds"] for s in stages) or 1
                part = stages[index]["seconds"]
                left = event.get("left")
                now = time.monotonic()
                if self._seen[0] != (key, event["stage"]) or (self._seen[1] and done < self._seen[1][-1][1]):
                    self._seen = ((key, event["stage"]), [])
                self._seen[1].append((now, done))
                while now - self._seen[1][0][0] > 90 and len(self._seen[1]) > 2:
                    self._seen[1].pop(0)
                if left is None:
                    left = plan.left(self._seen[1], part)
                stages = [{**s, "done": 1 if i < index else done if i == index else 0} for i, s in enumerate(stages)]
                change |= {"stages": stages, "stage": event["stage"],
                           "progress": (sum(s["seconds"] for s in stages[:index]) + part * done) / total,
                           "left_seconds": left + sum(s["seconds"] for s in stages[index + 1:])}
        if "note" in event:
            change["note"] = event["note"]
        if change:
            self.store.update("jobs", key, **change)

    def _finish(self, job: dict, result: dict) -> None:
        store = self.store
        if job["kind"] == "train" and store.get("looks", job["look"]):
            store.update("looks", job["look"], trained=result["face"])
        if job["kind"] in ("train", "voice") and result.get("voice") and store.get("avatars", job["avatar"]):
            store.update("avatars", job["avatar"], voice=result["voice"])
        video = store.get("videos", job["video"]) if job["video"] else None
        if video and job["kind"] == "video":
            store.update("videos", job["video"], result=result)
        if video and job["kind"] == "bigger" and video["result"]:
            store.update("videos", job["video"], result={**video["result"], "big": result})
