#!/bin/sh
# Build the screens and put them where the Python service hands them out. Only needed after a change in web/.
set -eu
cd "$(dirname "$0")/../web"
command -v pnpm >/dev/null || { echo "pnpm is missing. Install it with: npm install -g pnpm"; exit 1; }
[ -d node_modules ] || pnpm install --frozen-lockfile
NEXT_TELEMETRY_DISABLED=1 pnpm exec next build
rm -rf ../second_take/screens
cp -R out ../second_take/screens
echo "Done: second_take/screens"
