"""What the app remembers: people (avatars), their looks, clips, jobs and videos. One SQLite file in the data folder.

An avatar is one person with one voice. A look is that person in one set of clothes in one room, with a trained face of its own."""
import json
import re
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path

from . import config

_SCHEMA = """
create table if not exists avatars (id text primary key, name text not null, created real not null, consent text not null,
  voice_mode text not null default 'videos', voice text not null default '{}');
create table if not exists looks (id text primary key, avatar text not null references avatars(id) on delete cascade, name text not null,
  created real not null, trained text not null default '{}', linked text);
create table if not exists clips (id text primary key, avatar text not null references avatars(id) on delete cascade,
  look text references looks(id) on delete cascade,
  role text not null, name text not null, file text not null, created real not null, report text);
create table if not exists videos (id text primary key, avatar text not null references avatars(id) on delete cascade,
  look text references looks(id) on delete set null,
  title text not null, script text not null, options text not null, created real not null, result text);
create table if not exists jobs (id text primary key, kind text not null, avatar text, look text, video text, params text not null,
  state text not null, created real not null, started real, ended real, progress real not null default 0,
  stages text not null default '[]', stage text, left_seconds real, note text, error text, worked real not null default 0);
"""
_JSON = {"consent", "voice", "trained", "linked", "report", "options", "result", "params", "stages"}


class Store:
    def __init__(self, path: Path | None = None):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path or config.data() / "app.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("pragma foreign_keys = on")
        self._db.executescript(_SCHEMA)
        if "worked" not in {row["name"] for row in self._db.execute("pragma table_info(jobs)")}:          # made before this was counted
            self._db.execute("alter table jobs add column worked real not null default 0")
            self._db.commit()
        self.version = 0                         # goes up with every change; the screens listen to it
        self.changed = threading.Condition()

    def _row(self, row) -> dict | None:
        if row is None:
            return None
        return {k: json.loads(row[k]) if k in _JSON and row[k] else row[k] for k in row.keys()}

    def all(self, query: str, *values) -> list[dict]:
        with self._lock:
            return [self._row(r) for r in self._db.execute(query, values).fetchall()]

    def one(self, query: str, *values) -> dict | None:
        with self._lock:
            return self._row(self._db.execute(query, values).fetchone())

    def _write(self, query: str, values) -> None:
        with self._lock:
            self._db.execute(query, values)
            self._db.commit()
        self.touch()

    def touch(self) -> None:
        with self.changed:
            self.version += 1
            self.changed.notify_all()

    def add(self, table: str, **fields) -> dict:
        fields = {"id": secrets.token_hex(6), "created": time.time(), **fields}
        names = list(fields)
        self._write(f"insert into {table} ({', '.join(names)}) values ({', '.join('?' * len(names))})",
                    [json.dumps(v) if k in _JSON else v for k, v in fields.items()])
        return self.get(table, fields["id"])

    def get(self, table: str, key: str) -> dict | None:
        return self.one(f"select * from {table} where id = ?", key)

    def update(self, table: str, key: str, **fields) -> None:
        names = list(fields)
        self._write(f"update {table} set {', '.join(f'{n} = ?' for n in names)} where id = ?",
                    [json.dumps(v) if k in _JSON else v for k, v in fields.items()] + [key])

    def delete(self, table: str, key: str) -> None:
        self._write(f"delete from {table} where id = ?", (key,))


def avatar_dir(avatar: str) -> Path:
    return _inside("avatars", avatar)


def look_dir(avatar: str, look: str) -> Path:
    path = avatar_dir(avatar) / "looks" / look
    if not re.fullmatch(r"[0-9a-f]{12}", look):
        raise ValueError("unknown id")
    path.mkdir(parents=True, exist_ok=True)
    return path


def video_dir(video: str) -> Path:
    return _inside("videos", video)


def _inside(kind: str, key: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", key):
        raise ValueError("unknown id")
    path = config.data() / kind / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def forget(path: Path) -> None:
    """Delete one avatar's or one video's folder, and nothing outside the data folder."""
    if config.data().resolve() in path.resolve().parents:
        shutil.rmtree(path, ignore_errors=True)
