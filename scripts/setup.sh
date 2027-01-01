#!/bin/bash
# One command that makes everything ready: ./scripts/setup.sh
# It checks the computer, installs the parts of this project into this folder, and gets the public models after asking.
# ./scripts/setup.sh --yes downloads the models without asking.
set -euo pipefail
cd "$(dirname "$0")/.."

bold=$(tput bold 2>/dev/null || true); plain=$(tput sgr0 2>/dev/null || true)
say() { printf '\n%s%s%s\n' "$bold" "$1" "$plain"; }
stop() { printf '\n%s\n' "$1" >&2; exit 1; }

say "1. Programs"
lacking=()
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || lacking+=(ffmpeg)
command -v whisper-cli >/dev/null || lacking+=(whisper-cpp)
command -v uv >/dev/null || lacking+=(uv)
if [ ${#lacking[@]} -gt 0 ]; then
  if ! command -v brew >/dev/null; then
    stop "Missing: ${lacking[*]}. On a Mac get Homebrew first (https://brew.sh), then run this again. On Linux install ffmpeg, whisper.cpp (whisper-cli) and uv with your own package manager."
  fi
  echo "Homebrew will install: ${lacking[*]}"
  brew install "${lacking[@]}"
fi
if [ "$(uname)" = Darwin ] && ! command -v swiftc >/dev/null; then
  echo "Note: the Xcode command line tools are missing. Without them the calm mode moves the room a little together with the head."
  echo "To get them: xcode-select --install"
fi
echo "ffmpeg, whisper.cpp and uv are here."

say "2. Python parts (into .venv in this folder, about 1 GB)"
uv sync --frozen --no-dev

say "3. Is this computer strong enough?"
.venv/bin/python -m second_take check --computer || stop "Fix the lines marked STOP above, then run this again."

say "4. Public models"
.venv/bin/python -m second_take models "$@" || stop "The models are still missing. Run this again when you want to get them."

say "Ready."
echo "Start it with:  bash start"
