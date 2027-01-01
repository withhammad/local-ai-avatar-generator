"""The local service. It listens on 127.0.0.1 only and answers nobody but this computer's own browser."""
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import NAME, VERSION, config, doctor, models
from .engine import plan
from .jobs import Runner
from .store import Store, avatar_dir, forget, look_dir, video_dir

VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
SOUND = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".webm", ".mp4"}
CONSENT = ("This face and this voice are mine, or this person has clearly agreed to this use. "
           "I will not use the avatar to deceive anyone or to pretend to be someone else.")
MIN_SECONDS = 20
LOCAL = {"127.0.0.1", "localhost", "[::1]"}

store: Store
runner: Runner
pool: ThreadPoolExecutor


@asynccontextmanager
async def life(app: FastAPI):
    global store, runner, pool
    store, pool = Store(), ThreadPoolExecutor(2)
    runner = Runner(store)
    for clip in store.all("select * from clips where report is null"):           # the app was closed while a file was being checked
        pool.submit(examine, clip["id"])
    yield
    runner.close()
    pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title=NAME, version=VERSION, lifespan=life, docs_url="/api/docs", openapi_url="/api/openapi.json")


@app.middleware("http")
async def only_this_computer(request: Request, call_next):
    """Refuse other hosts (DNS rebinding) and requests that another website sends through the person's browser."""
    host = re.sub(r":\d+$", "", request.headers.get("host", ""))
    origin = request.headers.get("origin")
    if host not in LOCAL or (origin and re.sub(r"^https?://|:\d+$", "", origin) not in LOCAL):
        return JSONResponse({"detail": "This app only answers on this computer."}, 403)
    answer = await call_next(request)
    answer.headers["X-Content-Type-Options"] = "nosniff"
    answer.headers["Referrer-Policy"] = "no-referrer"
    answer.headers["X-Frame-Options"] = "DENY"
    return answer


@app.exception_handler(ValueError)
async def plain(_: Request, error: ValueError):
    return JSONResponse({"detail": str(error)}, 400)


def must(table: str, key: str, what: str) -> dict:
    found = store.get(table, key)
    if not found:
        raise HTTPException(404, f"This {what} does not exist any more.")
    return found


# ---------------------------------------------------------------- what the screens show

def clip_view(clip: dict) -> dict:
    return {"id": clip["id"], "role": clip["role"], "name": clip["name"], "report": clip["report"],
            "poster": f"/api/clips/{clip['id']}/poster" if (clip["report"] or {}).get("poster") else None}


def job_view(job: dict | None) -> dict | None:
    if not job:
        return None
    return {k: job[k] for k in ("id", "kind", "avatar", "look", "video", "state", "progress", "stages", "stage", "left_seconds", "note", "error",
                                "created", "started", "ended", "params")}


def last_job(kind: str, **where) -> dict | None:
    (column, value), = where.items()
    return store.one(f"select * from jobs where kind = ? and {column} = ? order by created desc limit 1", kind, value)


def usable(clips: list[dict], role: str) -> list[dict]:
    return [c for c in clips if c["role"] == role and c["report"] and not c["report"]["errors"]]


def speech_of(avatar: dict, clips: list[dict]) -> float:
    return sum(c["report"]["speech"] for c in usable(clips, "voice" if avatar["voice_mode"] == "recording" else "video"))


def seconds_of(look: dict, clips: list[dict]) -> float:
    """How much video of this look there is to choose movement from."""
    if look["linked"]:
        return look["linked"]["minutes"] * 60
    return sum(c["report"]["seconds"] for c in usable(clips, "video") if c["look"] == look["id"])


def look_view(look: dict, avatar: dict, clips: list[dict], full: bool = False) -> dict:
    mine, job, trained = [c for c in clips if c["look"] == look["id"]], last_job("train", look=look["id"]), look["trained"] or {}
    seconds, speech, voice = seconds_of(look, clips), speech_of(avatar, clips), avatar["voice"] or {}
    heard = bool(voice.get("ready")) or speech >= 10
    step = ("ready" if trained.get("steps") else "training" if job or look["linked"] or (voice.get("ready") and seconds >= MIN_SECONDS)
            else "voice" if seconds >= MIN_SECONDS else "videos")
    sizes = [(c["report"]["width"], c["report"]["height"]) for c in usable(mine, "video") if c["report"].get("width")]
    width, height = (look["linked"]["width"], look["linked"]["height"]) if look["linked"] else max(set(sizes), key=sizes.count, default=(0, 0))
    out = {"id": look["id"], "avatar": avatar["id"], "name": look["name"], "created": look["created"], "step": step, "trained": trained, "seconds": seconds,
           "wide": width > height * 0.6, "linked": look["linked"], "job": job_view(job), "checking": any(c["report"] is None for c in mine),
           "poster": f"/api/looks/{look['id']}/poster" if look["linked"] or any((c["report"] or {}).get("poster") and not c["report"]["errors"] for c in mine) else None}
    if full:
        parts = ("clips", "voice", "motion") if trained.get("steps") else ("voice",) if voice.get("ready") else ()
        out |= {"clips": [clip_view(c) for c in mine], "enough": seconds >= MIN_SECONDS, "min_seconds": MIN_SECONDS, "voice_ready": heard,
                "estimates": {q: sum(s["seconds"] for s in plan.training(seconds, speech, q, trained.get("steps", 0), parts)) for q in plan.QUALITY},
                "estimate_known": plan.known("face_steps"), "steps": plan.QUALITY}
    return out


def avatar_view(avatar: dict, full: bool = False) -> dict:
    """One person: a voice, and one or more looks."""
    clips = store.all("select * from clips where avatar = ? order by created", avatar["id"])
    looks = [look_view(x, avatar, clips, full) for x in store.all("select * from looks where avatar = ? order by created", avatar["id"])]
    speech, voice = speech_of(avatar, clips), avatar["voice"] or {}
    return {"id": avatar["id"], "name": avatar["name"], "created": avatar["created"], "consent": avatar["consent"], "voice_mode": avatar["voice_mode"],
            "voice": {"ready": False, "kind": None, "minutes": None, "linked": None, **voice}, "voice_job": job_view(last_job("voice", avatar=avatar["id"])),
            "speech": speech, "speech_enough": speech >= 10, "speech_trains": speech >= plan.VOICE_MINUTES * 60,
            "recordings": [clip_view(c) for c in clips if c["role"] == "voice"], "ready": any(x["step"] == "ready" for x in looks), "looks": looks,
            "checking": any(c["report"] is None for c in clips), "poster": next((x["poster"] for x in looks if x["poster"]), None)}


def video_view(video: dict) -> dict:
    avatar, look = store.get("avatars", video["avatar"]), store.get("looks", video["look"]) if video["look"] else None
    result, big = video["result"], (video["result"] or {}).get("big")
    job = store.one("select * from jobs where kind in ('video', 'bigger') and video = ? order by created desc limit 1", video["id"])
    where = f"/api/videos/{video['id']}"
    return {"id": video["id"], "avatar": video["avatar"], "avatar_name": avatar["name"] if avatar else "", "look": video["look"],
            "look_name": look["name"] if look else "", "title": video["title"], "script": video["script"], "options": video["options"],
            "created": video["created"], "result": result, "job": job_view(job), "file": f"{where}/file" if result else None,
            "file_4k": f"{where}/file?size=4k" if big else None, "poster": f"{where}/poster" if result else None,
            "can_4k": bool(result and not big and min(result["width"], result["height"]) < 2160),
            "seconds_4k": sum(s["seconds"] for s in plan.bigger(result["seconds"])) if result and not big else None}


@app.get("/api/state")
def state():
    busy = store.one("select * from jobs where state in ('running', 'stopping') order by started desc limit 1")
    waiting = store.all("select * from jobs where state = 'waiting' order by created")
    return {"name": NAME, "version": VERSION, "now": time.time(), "avatars": [avatar_view(a) for a in store.all("select * from avatars order by created desc")],
            "videos": [video_view(v) for v in store.all("select * from videos order by created desc")],
            "busy": job_view(busy), "waiting": [job_view(j) for j in waiting], "models_missing": [m.id for m in models.missing()],
            "consent_text": CONSENT, "trained_folders": config.trained_folders()}


@app.get("/api/events")
def events():
    """Tells the screens that something changed. They then ask for what they need."""
    def stream():
        seen = -1
        while True:
            with store.changed:
                store.changed.wait_for(lambda: store.version != seen, timeout=15)
                fresh, seen = store.version != seen, store.version
            yield f"data: {seen}\n\n" if fresh else ": still here\n\n"
            time.sleep(0.4)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@app.get("/api/computer")
def computer():
    return doctor.report()


@app.post("/api/models/{name}/download")
def get_model(name: str):
    if name not in models.BY_ID:
        raise HTTPException(404, "There is no such model.")
    if models.BY_ID[name].ready():
        raise HTTPException(409, "This model is already here.")
    open_ = store.one("select * from jobs where kind = 'model' and state in ('waiting', 'running') and params = ?", json.dumps({"model": name}))
    return job_view(open_ or runner.add("model", model=name))


@app.get("/api/models/jobs")
def model_jobs():
    return [job_view(j) for j in store.all("select * from jobs where kind = 'model' order by created desc limit 20")]


# ---------------------------------------------------------------- the coach while filming

_glance = threading.Lock()
_detector = None


def glance(picture: bytes, scale: float) -> dict:
    """One small picture from the live camera: what would make the video better? Nothing is saved."""
    global _detector
    import cv2
    import numpy as np
    from .engine.face import align, landmarks
    frame = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "This is not a picture.")
    with _glance:
        _detector = _detector or landmarks.detector(None, faces=2)
        points, count = _detector(frame), _detector.count
    if points is None:
        return {"good": False, "text": "Your face is not visible. Sit in the middle of the picture."}
    height, width = frame.shape[:2]
    span = float(align.eye_span(points[None])[0])
    turn = float(points[1, 0] - (points[33, 0] + points[263, 0]) / 2) / span
    x0, y0 = np.maximum(points.min(0), 0).astype(int)
    x1, y1 = points.max(0).astype(int)
    light = float(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean()) if x1 > x0 and y1 > y0 else 0.0
    for wrong, text in (
        (count > 1, "Two people are visible. Only one can be in the picture."),
        (points[:, 1].min() < 0 or points[:, 1].max() > height or points[:, 0].min() < 0 or points[:, 0].max() > width or span > width * 0.3,
         "Too close. Move back a little, so the whole head is visible."),
        (span * scale < 80, "Come closer, or use a camera with a better picture."),
        (abs((points[33, 0] + points[263, 0]) / 2 - width / 2) > width * 0.18, "Sit in the middle of the picture."),
        (abs(turn) > 0.22, "Turn your face to the camera."),
        (light < 70, "More light on your face. Sit opposite a window or a lamp."),
        (light > 215, "The light on your face is too bright."),
    ):
        if wrong:
            return {"good": False, "text": text}
    return {"good": True, "text": "The picture is good."}


@app.post("/api/glance")
async def look_at_camera(request: Request, scale: float = 1.0):
    picture = await request.body()
    if len(picture) > 3_000_000:
        raise HTTPException(413, "This picture is too big.")
    return await run_in_threadpool(glance, picture, min(max(scale, 0.1), 10))


# ---------------------------------------------------------------- avatars

class Consent(BaseModel):
    who: str = Field(pattern="^(me|other)$")
    person: str = Field(min_length=2, max_length=80)
    agreed: bool


class NewAvatar(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    consent: Consent


class AvatarChange(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=60)
    voice_mode: str | None = Field(None, pattern="^(videos|recording)$")


@app.post("/api/avatars")
def new_avatar(body: NewAvatar):
    if not body.consent.agreed:
        raise HTTPException(400, "Nothing can be trained without your confirmation.")
    consent = {"who": body.consent.who, "person": body.consent.person.strip(), "text": CONSENT, "at": time.time()}
    avatar = store.add("avatars", name=body.name.strip(), consent=consent)
    store.add("looks", avatar=avatar["id"], name="First look")
    (avatar_dir(avatar["id"]) / "consent.json").write_text(json.dumps(consent, indent=2, ensure_ascii=False))
    return avatar_view(avatar, True)


@app.get("/api/avatars/{key}")
def one_avatar(key: str):
    return avatar_view(must("avatars", key, "avatar"), True)


@app.patch("/api/avatars/{key}")
def change_avatar(key: str, body: AvatarChange):
    must("avatars", key, "avatar")
    change = {k: v for k, v in body.model_dump().items() if v is not None}
    if change:
        store.update("avatars", key, **change)
    return avatar_view(store.get("avatars", key), True)


@app.delete("/api/avatars/{key}")
def delete_avatar(key: str):
    must("avatars", key, "avatar")
    if store.one("select id from jobs where avatar = ? and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "This avatar is being worked on. Stop that first.")
    for video in store.all("select id from videos where avatar = ?", key):
        forget(video_dir(video["id"]))
    store.delete("avatars", key)
    forget(avatar_dir(key))
    return {"ok": True}


class LookName(BaseModel):
    name: str = Field(min_length=1, max_length=40)


@app.post("/api/avatars/{key}/looks")
def new_look(key: str, body: LookName):
    """Other clothes or another room for the same person. The voice and the agreement stay the same."""
    avatar = must("avatars", key, "avatar")
    look = store.add("looks", avatar=key, name=body.name.strip())
    return look_view(look, avatar, [], True)


@app.patch("/api/looks/{key}")
def rename_look(key: str, body: LookName):
    must("looks", key, "look")
    store.update("looks", key, name=body.name.strip())
    return {"ok": True}


@app.delete("/api/looks/{key}")
def delete_look(key: str):
    look = must("looks", key, "look")
    if store.one("select id from jobs where look = ? and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "These clothes are being worked on. Stop that first.")
    if len(store.all("select id from looks where avatar = ?", look["avatar"])) == 1:
        raise HTTPException(409, "An avatar needs at least one look. To remove everything, delete the avatar.")
    for clip in store.all("select * from clips where look = ?", key):
        if clip["file"]:
            (config.data() / clip["file"]).unlink(missing_ok=True)
            (config.data() / clip["file"]).with_suffix(".poster.jpg").unlink(missing_ok=True)
    store.delete("looks", key)
    forget(look_dir(look["avatar"], key))
    return {"ok": True}


@app.get("/api/looks/{key}/poster")
def look_poster(key: str):
    look = must("looks", key, "look")
    if look["linked"]:
        return picture(look_dir(look["avatar"], key) / "poster.jpg")
    clip = next((c for c in store.all("select * from clips where look = ? order by created", key) if (c["report"] or {}).get("poster") and not c["report"]["errors"]), None)
    if not clip:
        raise HTTPException(404, "There is no picture yet.")
    return picture((config.data() / clip["file"]).with_suffix(".poster.jpg"))


# ---------------------------------------------------------------- faces and voices that were trained before

class Folder(BaseModel):
    folder: str = Field(min_length=1, max_length=1000)


class FoundFace(BaseModel):
    folder: str = Field(max_length=1000)
    name: str = Field(min_length=1, max_length=40)
    motion: str | None = Field(None, max_length=1000)


class UseTrained(BaseModel):
    faces: list[FoundFace] = Field(default=[], max_length=20)
    voice: str | None = Field(None, max_length=1000)


@app.post("/api/trained/find")
def find_trained(body: Folder):
    """What is in a folder on this computer. It only looks: nothing there is changed."""
    from .engine import person
    return person.found_in(body.folder.strip().strip("'\""))


@app.post("/api/avatars/{key}/trained")
def use_trained(key: str, body: UseTrained):
    """Add looks (and a voice) from folders that were trained before. The files stay where they are."""
    from .engine import person
    from .engine.face.project import Project
    avatar = must("avatars", key, "avatar")
    ready_or_say()
    if store.one("select id from jobs where avatar = ? and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "This avatar is being worked on. Wait until that is finished, or stop it first.")
    made = []
    for face in body.faces:
        empty = next((x for x in store.all("select * from looks where avatar = ? order by created", key)
                      if not x["linked"] and not x["trained"] and not store.one("select id from clips where look = ?", x["id"])), None)
        look = empty or store.add("looks", avatar=key, name=face.name.strip())
        try:
            found = person.link_face(face.folder, face.motion, look_dir(key, look["id"]))
        except ValueError:
            if not empty:
                store.delete("looks", look["id"])
                forget(look_dir(key, look["id"]))
            raise
        store.update("looks", look["id"], name=face.name.strip(), linked={"folder": face.folder, "motion": face.motion, **found})
        made.append(look["id"])
    if body.voice:
        looks = [x["id"] for x in store.all("select * from looks where avatar = ?", key) if x["linked"]]
        voice = person.link_voice(body.voice, person.voice_home(key), [Project.at(look_dir(key, x) / "face", config.models()) for x in looks])
        store.update("avatars", key, voice_mode="linked", voice={"ready": True, "kind": voice["kind"], "minutes": None, "linked": voice["linked"]})
        if not made:
            runner.add("voice", avatar=key)
    for look in made:
        runner.add("train", avatar=key, look=look, quality="linked")
    return avatar_view(store.get("avatars", key), True)


# ---------------------------------------------------------------- files

@app.post("/api/avatars/{key}/clips")
def add_clip(key: str, role: str = Form("video"), look: str | None = Form(None), file: UploadFile = File(...)):
    must("avatars", key, "avatar")
    if role == "video" and (must("looks", look or "", "look")["avatar"] != key or store.get("looks", look)["linked"]):
        raise HTTPException(409, "Videos cannot be added to this look.")
    suffix = Path(file.filename or "").suffix.lower()
    if role not in ("video", "voice") or suffix not in (VIDEO if role == "video" else SOUND):
        raise HTTPException(415, f"{Path(file.filename or 'This file').name} is not a {'video' if role == 'video' else 'sound'} file this app can read.")
    clip = store.add("clips", avatar=key, look=look if role == "video" else None, role=role, name=Path(file.filename).name[:120], file="")
    folder = avatar_dir(key) / ("videos" if role == "video" else "recordings")
    folder.mkdir(exist_ok=True)
    target = folder / f"{clip['id']}{suffix}"
    with target.open("wb") as sink:
        shutil.copyfileobj(file.file, sink, 1 << 20)
    store.update("clips", clip["id"], file=str(target.relative_to(config.data())))
    pool.submit(examine, clip["id"])
    return clip_view(store.get("clips", clip["id"]))


def examine(key: str) -> None:
    """Check one file in a process of its own, so a damaged file can never take the app down."""
    clip = store.get("clips", key)
    if not clip or not clip["file"]:
        return
    done = subprocess.run([sys.executable, "-m", "second_take.engine.look", str(config.data() / clip["file"]), clip["role"]],
                          cwd=config.ROOT, capture_output=True, text=True)
    lines = [line for line in done.stdout.splitlines() if line.startswith("@@")]
    report = json.loads(lines[-1][2:]) if lines else {"errors": ["This file could not be read."], "warnings": [], "seconds": 0, "speech": 0}
    if store.get("clips", key):
        if new := report.pop("file", None):
            store.update("clips", key, file=str(Path(new).resolve().relative_to(config.data().resolve())))
        store.update("clips", key, report=report)


@app.delete("/api/clips/{key}")
def delete_clip(key: str):
    clip = must("clips", key, "file")
    look = store.get("looks", clip["look"]) if clip["look"] else None
    job = last_job("train", look=look["id"]) if look else None
    if look and (look["trained"] or (job and job["state"] in ("running", "waiting", "stopping", "stopped"))):
        raise HTTPException(409, "This look was trained with this video, so the video has to stay. Add a new look for other videos.")
    path = config.data() / clip["file"]
    path.unlink(missing_ok=True)
    path.with_suffix(".poster.jpg").unlink(missing_ok=True)
    store.delete("clips", key)
    return {"ok": True}


@app.get("/api/clips/{key}/poster")
def clip_poster(key: str):
    clip = must("clips", key, "file")
    return picture((config.data() / clip["file"]).with_suffix(".poster.jpg"))


@app.get("/api/clips/{key}/file")
def clip_file(key: str):
    return media_file(config.data() / must("clips", key, "file")["file"])


def picture(path: Path):
    if not path.is_file():
        raise HTTPException(404, "There is no picture yet.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


def media_file(path: Path, name: str | None = None):
    if not path.is_file():
        raise HTTPException(404, "This file is not there any more.")
    return FileResponse(path, filename=name, content_disposition_type="attachment" if name else "inline", headers={"Cache-Control": "no-cache"})


class Training(BaseModel):
    quality: str = Field(pattern="^(quick|good|best)$")


@app.post("/api/looks/{key}/train")
def train(key: str, body: Training):
    look = must("looks", key, "look")
    avatar = store.get("avatars", look["avatar"])
    clips = store.all("select * from clips where avatar = ?", avatar["id"])
    if look["linked"]:
        raise HTTPException(409, "This look was trained in another folder.")
    if any(c["report"] is None for c in clips):
        raise HTTPException(409, "Your files are still being checked. Wait a moment.")
    if seconds_of(look, clips) < MIN_SECONDS:
        raise HTTPException(400, f"There is too little video: at least {MIN_SECONDS} seconds are needed.")
    if not (avatar["voice"] or {}).get("ready") and speech_of(avatar, clips) < 10:
        raise HTTPException(400, "There is too little speech to copy the voice: at least 10 seconds are needed.")
    if store.one("select id from jobs where look = ? and kind = 'train' and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "This look is already being trained.")
    ready_or_say()
    return job_view(runner.add("train", avatar=avatar["id"], look=key, quality=body.quality))


@app.post("/api/avatars/{key}/voice/learn")
def learn_voice(key: str):
    """Learn the voice once more, from everything that is there now."""
    avatar = must("avatars", key, "avatar")
    if avatar["voice_mode"] == "linked":
        raise HTTPException(409, "This voice was trained in another folder.")
    if speech_of(avatar, store.all("select * from clips where avatar = ?", key)) < 10:
        raise HTTPException(400, "There is too little speech to copy the voice: at least 10 seconds are needed.")
    if store.one("select id from jobs where avatar = ? and kind in ('train', 'voice') and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "This avatar is being worked on. Wait until that is finished, or stop it first.")
    ready_or_say()
    return job_view(runner.add("voice", avatar=key, again=True))


def ready_or_say() -> None:
    lacking = models.missing()
    if lacking:
        raise HTTPException(409, f"Some parts are missing: {', '.join(m.title for m in lacking)}. Get them on “This computer”.")


@app.get("/api/looks/{key}/preview")
def preview(key: str):
    """The newest picture of the training: real pictures above, drawn ones below."""
    sheets = sorted((look_dir(must("looks", key, "look")["avatar"], key) / "face" / "renderer").glob("*.jpg"))
    if not sheets:
        raise HTTPException(404, "There is no picture yet.")
    return picture(sheets[-1])


@app.get("/api/looks/{key}/test")
def test_video(key: str):
    return media_file(look_dir(must("looks", key, "look")["avatar"], key) / "test.mp4")


@app.get("/api/avatars/{key}/voice")
def voice_sample(key: str):
    must("avatars", key, "avatar")
    return media_file(avatar_dir(key) / "voice" / "hello.wav")


# ---------------------------------------------------------------- jobs

@app.post("/api/jobs/{key}/stop")
def stop(key: str):
    job = must("jobs", key, "job")
    if job["state"] not in ("running", "waiting"):
        raise HTTPException(409, "This is not running.")
    runner.stop(job)
    return job_view(store.get("jobs", key))


@app.post("/api/jobs/{key}/resume")
def resume(key: str):
    job = must("jobs", key, "job")
    if job["state"] not in ("stopped", "failed"):
        raise HTTPException(409, "This is already running or finished.")
    ready_or_say() if job["kind"] != "model" else None
    runner.resume(job)
    return job_view(store.get("jobs", key))


# ---------------------------------------------------------------- videos

class Options(BaseModel):
    movement: str = Field("calm", pattern="^(calm|natural)$")
    shape: str = Field("filmed", pattern="^(filmed|upright)$")
    polish: bool = False


class NewVideo(BaseModel):
    avatar: str
    look: str
    script: str = Field(min_length=2, max_length=4000)
    title: str | None = Field(None, max_length=80)
    options: Options = Options()
    voice_of: str | None = None          # another video with the same words: keep its voice, choose other movement


class TitleChange(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def title_of(script: str) -> str:
    first = re.split(r"(?<=[.!?])\s", " ".join(script.split()))[0].rstrip(".")
    return first if len(first) <= 60 else first[:57].rsplit(" ", 1)[0] + "…"


def chosen_look(body: NewVideo) -> tuple[dict, dict]:
    avatar, look = must("avatars", body.avatar, "avatar"), must("looks", body.look, "look")
    if look["avatar"] != avatar["id"]:
        raise HTTPException(404, "This look belongs to another avatar.")
    return avatar, look


@app.post("/api/estimate")
def estimate(body: NewVideo):
    avatar, look = chosen_look(body)
    seconds = plan.speech_seconds(body.script)
    stages = plan.video(seconds, body.options.model_dump())
    return {"speech": seconds, "work": sum(s["seconds"] for s in stages), "known": plan.known("draw"),
            "room": seconds_of(look, store.all("select * from clips where look = ?", look["id"]))}


@app.post("/api/videos")
def new_video(body: NewVideo):
    avatar, look = chosen_look(body)
    if not (look["trained"] or {}).get("steps"):
        raise HTTPException(409, "This look is not trained yet.")
    ready_or_say()
    script = re.sub(r"[ \t]+", " ", body.script).strip()
    voice = video_dir(must("videos", body.voice_of, "video")["id"]) if body.voice_of else None
    if voice and (store.get("videos", body.voice_of)["script"] != script or store.get("videos", body.voice_of)["avatar"] != avatar["id"]):
        raise HTTPException(409, "The voice can only be kept when the words stay the same.")
    video = store.add("videos", avatar=avatar["id"], look=look["id"], title=(body.title or "").strip() or title_of(script), script=script,
                      options=body.options.model_dump())
    for name in ("words.json", "voice.wav"):
        if voice and (voice / name).exists():
            shutil.copyfile(voice / name, video_dir(video["id"]) / name)
    runner.add("video", avatar=avatar["id"], look=look["id"], video=video["id"])
    return video_view(video)


@app.post("/api/videos/{key}/bigger")
def make_4k(key: str):
    """The person looked at the Full HD video and said it is good."""
    video = must("videos", key, "video")
    if not video["result"]:
        raise HTTPException(409, "This video is not finished yet.")
    if video["result"].get("big"):
        raise HTTPException(409, "This video is there in 4K already.")
    if not models.BY_ID["sharp"].ready():
        raise HTTPException(409, "4K needs Real-ESRGAN. Get it on “This computer”.")
    if store.one("select id from jobs where video = ? and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "This video is being worked on already.")
    runner.add("bigger", avatar=video["avatar"], look=video["look"], video=key)
    return video_view(video)


@app.get("/api/videos/{key}")
def one_video(key: str):
    return video_view(must("videos", key, "video"))


@app.patch("/api/videos/{key}")
def rename_video(key: str, body: TitleChange):
    must("videos", key, "video")
    store.update("videos", key, title=body.title.strip())
    return video_view(store.get("videos", key))


@app.delete("/api/videos/{key}")
def delete_video(key: str):
    must("videos", key, "video")
    if store.one("select id from jobs where video = ? and state in ('running', 'stopping', 'waiting')", key):
        raise HTTPException(409, "This video is being made. Stop that first.")
    store.delete("videos", key)
    forget(video_dir(key))
    return {"ok": True}


@app.get("/api/videos/{key}/file")
def video_file(key: str, download: bool = False, size: str = "full"):
    video = must("videos", key, "video")
    name = re.sub(r"[^\w -]", "", video["title"]).strip() or "video"
    big = size == "4k"
    return media_file(video_dir(key) / ("final_4k.mp4" if big else "final.mp4"), f"{name}{' 4K' if big else ''}.mp4" if download else None)


@app.get("/api/videos/{key}/voice")
def video_voice(key: str):
    """The spoken script. It is there long before the picture is."""
    must("videos", key, "video")
    return media_file(video_dir(key) / "voice.wav")


@app.get("/api/videos/{key}/poster")
def video_poster(key: str):
    must("videos", key, "video")
    return picture(video_dir(key) / "poster.jpg")


# ---------------------------------------------------------------- the screens themselves

class Screens(StaticFiles):
    """Plain files of the exported web app; /videos finds videos.html."""

    async def get_response(self, path, scope):
        plain = path.strip("/")
        if "." not in Path(plain).name and (SCREENS / f"{plain}.html").is_file():
            path = f"{plain}.html"
        answer = await super().get_response(path, scope)
        if "_next/static" not in path:
            answer.headers["Cache-Control"] = "no-cache"
        return answer


SCREENS = Path(__file__).parent / "screens"
if SCREENS.is_dir():
    app.mount("/", Screens(directory=SCREENS, html=True))
