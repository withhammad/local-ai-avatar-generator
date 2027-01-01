"""second-take start | check | models"""
import argparse
import sys
import threading
import webbrowser

from . import NAME, config, doctor, models


def start(args) -> int:
    import uvicorn
    if not (config.ROOT / "second_take" / "screens" / "index.html").exists():
        print("The screens are missing (second_take/screens). Build them with scripts/build-web.sh")
        return 1
    address = f"http://localhost:{config.PORT}"
    print(f"{NAME} runs at {address}\nClose it with Ctrl-C. Work that is running is saved first.")
    if not args.quiet:
        threading.Timer(1.2, webbrowser.open, (address,)).start()
    uvicorn.run("second_take.api:app", host=config.HOST, port=config.PORT, log_level="warning", timeout_graceful_shutdown=3)
    return 0


def check(args) -> int:
    found = doctor.report()
    sign = {"good": "ok  ", "warn": "note", "bad": "STOP"}
    for c in found["checks"]:
        print(f"[{sign[c['state']]}] {c['title']}: {c['text']}" + (f"\n       {c['fix'] or ''} {c['command'] or ''}".rstrip() if c["fix"] or c["command"] else ""))
    if args.computer:
        fits = not any(c["state"] == "bad" for c in found["checks"])
        print("\nThis computer can run it." if fits else "\nNot yet. See the lines marked STOP.")
        return 0 if fits else 1
    for m in found["models"]:
        state = "ok  " if m["ready"] else "STOP" if m["needed"] else "note"
        print(f"[{state}] {m['title']} ({m['licence']}): " + ("here" if m["ready"] else f"missing, {m['size'] / 1e6:,.0f} MB{'' if m['needed'] else ', optional'}"))
    print("\nReady." if found["ready"] else "\nNot ready yet. See the lines marked STOP.")
    return 0 if found["ready"] else 1


def get(args) -> int:
    wanted = [models.BY_ID[i] for i in args.id] if args.id else models.missing()
    if not wanted:
        print("Every needed model is here.")
        return 0
    print("These files come from their authors' own pages:\n")
    for m in wanted:
        print(f"  {m.title:24} {m.size / 1e6:7,.0f} MB  {m.licence:30} {m.page}")
    print(f"\n  Together {sum(m.size for m in wanted) / 1e9:.1f} GB, into {config.models()}")
    if not args.yes and input("\nDownload them now? [y/N] ").strip().lower() not in ("y", "yes"):
        return 1
    for m in wanted:
        print(f"\n{m.title}")
        models.download(m.id, lambda done, total: print(f"\r  {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", end="", flush=True))
    print("\n\nDone.")
    return 0


def main() -> None:
    top = argparse.ArgumentParser(prog="second-take", description="Local AI avatar studio. Everything stays on this computer.")
    parts = top.add_subparsers(dest="command")
    one = parts.add_parser("start", help="start the app and open it in the browser")
    one.add_argument("--quiet", action="store_true", help="do not open the browser")
    one.set_defaults(run=start)
    three = parts.add_parser("check", help="check this computer")
    three.add_argument("--computer", action="store_true", help="only the computer and its programs, not the models")
    three.set_defaults(run=check)
    two = parts.add_parser("models", help="download the public models that are missing")
    two.add_argument("id", nargs="*", choices=[*models.BY_ID, []], help="only these models")
    two.add_argument("--yes", action="store_true", help="do not ask")
    two.set_defaults(run=get)
    args = top.parse_args()
    try:
        sys.exit(args.run(args) if args.command else start(argparse.Namespace(quiet=False)))
    except ValueError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
