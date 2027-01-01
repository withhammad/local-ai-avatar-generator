"""How a job talks to the app: one line of JSON per event. Also: stopping at a safe moment when the person presses Stop."""
import json
import signal
import time
from contextlib import contextmanager

_sent = {"time": 0.0, "stage": None}
_state = {"patient": False, "asked": False}


def say(**event) -> None:
    print("@@" + json.dumps(event, ensure_ascii=False), flush=True)


def stage(name: str, done: float = 0.0, left: float | None = None) -> None:
    """Where the job is. Sent at most twice a second, so a fast loop can call it for every picture."""
    now = time.monotonic()
    if name == _sent["stage"] and 0 < done < 1 and now - _sent["time"] < 0.5:
        return
    _sent.update(time=now, stage=name)
    say(stage=name, done=round(float(done), 4), **({} if left is None else {"left": round(float(left))}))


def listen() -> None:
    """Stop comes as Ctrl-C. Normally it ends the work at once; inside `patiently` it waits for `pause_here`."""
    def asked(*_):
        if _state["patient"]:
            _state["asked"] = True
        else:
            raise KeyboardInterrupt
    signal.signal(signal.SIGINT, asked)


@contextmanager
def patiently():
    _state.update(patient=True, asked=False)
    try:
        yield
    finally:
        _state["patient"] = False
    if _state["asked"]:
        raise KeyboardInterrupt


def asked() -> bool:
    return _state["asked"]


def pause_here() -> None:
    """A moment at which the work can stop without losing anything."""
    if _state["asked"]:
        _state.update(patient=False, asked=False)
        raise KeyboardInterrupt


def part(name: str, start: float, end: float):
    """A reporter for a piece of a stage: 0..1 becomes start..end."""
    return lambda share: stage(name, start + (end - start) * min(1.0, max(0.0, share)))
