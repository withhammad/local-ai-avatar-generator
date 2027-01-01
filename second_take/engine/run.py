"""One job, in a process of its own: python -m second_take.engine.run <ticket.json>"""
import json
import os
import sys
import traceback
from pathlib import Path

from . import events


def work(ticket: dict) -> dict:
    if ticket["kind"] == "model":
        from .. import models
        name = ticket["params"]["model"]
        title = models.BY_ID[name].title
        events.say(stages=[{"id": "download", "title": f"Downloading {title}", "seconds": 60, "done": 0}])
        models.download(name, lambda done, total: events.stage("download", done / max(total, 1)))
        return {"ready": True}
    if ticket["kind"] == "train":
        from . import train
        return train.run(ticket)
    if ticket["kind"] == "voice":
        from . import train
        return train.learn_voice(ticket)
    from . import make
    return make.bigger(ticket) if ticket["kind"] == "bigger" else make.run(ticket)


def main() -> None:
    ticket = json.loads(Path(sys.argv[1]).read_text())
    events.listen()
    code = 1
    try:
        result = work(ticket)
        events.say(result=result)
        code = 0
    except KeyboardInterrupt:
        code = 130
    except ValueError as error:                          # the engine's own messages are written for the person
        traceback.print_exc()
        events.say(error=f"{str(error)[:1].upper()}{str(error)[1:]}")
    except Exception as error:
        traceback.print_exc()
        full = "out of memory" in str(error).lower()
        events.say(error="The memory of this computer is full. Close other big programs, then press Try again." if full else
                   f"This step stopped with a problem ({type(error).__name__}). Press Try again. The details are in data/logs/{ticket['id']}.log")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                       # helpers that are still loading data must not keep the job alive


if __name__ == "__main__":
    main()
