#!/bin/bash
# Unload and remove the paper-trading LaunchAgents installed by install_launchd.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AGENTS_DIR="${HOME}/Library/LaunchAgents"
DOMAIN="gui/$(id -u)"

for src in "${ROOT}/deploy/launchd/"*.plist; do
  base="$(basename "$src")"
  dest="${AGENTS_DIR}/${base}"
  launchctl bootout "${DOMAIN}" "${dest}" 2>/dev/null || launchctl unload "${dest}" 2>/dev/null || true
  rm -f "${dest}"
  echo "removed ${base}"
done
