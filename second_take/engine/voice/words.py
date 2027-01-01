"""Words: cutting a script into pieces, listening back, and counting what was said differently."""
import re
import subprocess
from pathlib import Path

from ... import config, models

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
         "nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
LONGEST = 130            # letters spoken in one go: long enough to sound connected, short enough to stay exact


def number(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")
    for size, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return f"{number(n // size)} {name}" + (f" {number(n % size)}" if n % size else "")
    return str(n)


def _year(n: int) -> str:
    """1999 is nineteen ninety nine, 2027 is twenty twenty seven, 2005 is two thousand five."""
    if n % 1000 < 10 or not 1100 <= n < 2100:
        return number(n)
    rest = n % 100
    return f"{number(n // 100)} {'hundred' if rest == 0 else ('oh ' if rest < 10 else '') + number(rest)}"


_MONEY = {"$": "dollars", "€": "euros", "£": "pounds"}


def spoken(text: str) -> str:
    """The script as it is said aloud: numbers and signs become words."""
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("…", "..."), (" – ", ", "), (" — ", ", "), ("–", "-"), ("—", ", ")):
        text = text.replace(old, new)
    decimals = lambda m: f"{number(int(m[1]))} point {' '.join(_ONES[int(d)] for d in m[2])}"
    amount = lambda s: re.sub(r"(\d+)\.(\d+)", decimals, s) if "." in s else number(int(s)) if len(s) <= 12 else s
    text = re.sub(r"\d{1,3}(?:,\d{3})+", lambda m: f"{m[0].replace(',', '')}#", text)          # 1,250 is an amount, 1250 may be a year
    text = re.sub(r"([$€£])\s?(\d+(?:\.\d+)?)#?", lambda m: f"{amount(m[2])} {_MONEY[m[1]]}", text)
    text = re.sub(r"(\d+)#", lambda m: amount(m[1]), text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: f"{amount(m[1])} percent", text)
    text = text.replace("&", " and ").replace("+", " plus ").replace("@", " at ")
    text = re.sub(r"(\d+)\.(\d+)", decimals, text)
    text = re.sub(r"\d+", lambda m: _year(int(m[0])) if len(m[0]) == 4 else amount(m[0]), text)
    return re.sub(r"\s+", " ", text).strip()


def groups(script: str) -> list[tuple[str, bool]]:
    """(text, whether a new paragraph follows) in the order they are spoken."""
    out = []
    for paragraph in (p for p in re.split(r"\n\s*\n|\n", script) if p.strip()):
        pieces, now = [], ""
        for sentence in re.split(r"(?<=[.!?])\s+", spoken(paragraph)):
            for bit in _short(sentence):
                if now and len(now) + len(bit) > LONGEST:
                    pieces.append(now)
                    now = bit
                else:
                    now = f"{now} {bit}".strip()
        pieces.append(now)
        out += [(p, i == len(pieces) - 1) for i, p in enumerate(pieces) if re.search(r"\w", p)]
    return out


def _short(sentence: str, most: int = 240) -> list[str]:
    """A very long sentence, cut at a comma or between two words."""
    out = []
    while len(sentence) > most:
        at = max(sentence.rfind(c, 60, most) for c in (", ", "; ", ": "))
        at = at + 1 if at > 0 else sentence.rfind(" ", 0, most)
        at = at if at > 0 else most
        out.append(sentence[:at].strip())
        sentence = sentence[at:].strip()
    return out + [sentence]


def plain(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", spoken(text).lower().replace("-", " ")).replace("'", "").split()


def differences(wanted: str, heard: str) -> int:
    """How many words are wrong, missing or too many. Words written apart or together count as the same."""
    a, b = plain(wanted), plain(heard)
    if "".join(a) == "".join(b):
        return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1]


def listen(files: list[Path]) -> list[str]:
    """What is said in each file, written down by Whisper."""
    if not files:
        return []
    done = subprocess.run(["whisper-cli", "-m", str(models.need("words")), "-l", "en", "-nt", "-np", "-otxt",
                           *(["-ng"] if config.device() == "cpu" else []), *map(str, files)],
                          capture_output=True, text=True)
    if done.returncode:
        raise ValueError("whisper.cpp could not listen to the voice. Install it again with: brew install whisper-cpp")
    out = []
    for file in files:
        said = Path(f"{file}.txt")
        out.append(" ".join(said.read_text().split()) if said.exists() else "")
        said.unlink(missing_ok=True)
    return out
