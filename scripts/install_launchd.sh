#!/bin/bash
# Install the paper-trading LaunchAgents for this checkout.
#
# Fills the repo path into deploy/launchd/*.plist, writes them to
# ~/Library/LaunchAgents, and loads them with launchctl. Logs go to data/.
# Jobs run through scripts/run_job.sh, which loads .env and finds uv.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AGENTS_DIR="${HOME}/Library/LaunchAgents"
TEMPLATE_DIR="${ROOT}/deploy/launchd"
DOMAIN="gui/$(id -u)"

find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [[ -x "${HOME}/.local/bin/uv" ]]; then
    echo "${HOME}/.local/bin/uv"
    return 0
  fi
  local homebrew_uv="${TRADECRUMB_HOMEBREW_UV:-/opt/homebrew/bin/uv}"
  if [[ -x "$homebrew_uv" ]]; then
    echo "$homebrew_uv"
    return 0
  fi
  return 1
}

if ! UV_BIN="$(find_uv)"; then
  echo "uv not found (tried PATH, ~/.local/bin/uv, /opt/homebrew/bin/uv)" >&2
  exit 1
fi

if [[ ! -f "${ROOT}/.env" ]]; then
  echo "missing ${ROOT}/.env — copy .env.example and fill in the paper keys before loading agents" >&2
  exit 1
fi

mkdir -p "${ROOT}/data" "${AGENTS_DIR}"
echo "using uv at ${UV_BIN}"
echo "repo ${ROOT}"

for src in "${TEMPLATE_DIR}"/*.plist; do
  base="$(basename "$src")"
  dest="${AGENTS_DIR}/${base}"
  python3 - "$src" "$dest" "$ROOT" <<'PY'
import sys
src, dest, root = sys.argv[1:]
text = open(src, encoding="utf-8").read().replace("__REPO_ROOT__", root)
if "__REPO_ROOT__" in text:
    raise SystemExit("placeholder was not replaced")
open(dest, "w", encoding="utf-8").write(text)
PY
  launchctl bootout "${DOMAIN}" "${dest}" 2>/dev/null || launchctl unload "${dest}" 2>/dev/null || true
  if ! launchctl bootstrap "${DOMAIN}" "${dest}"; then
    launchctl load -w "${dest}"
  fi
  echo "loaded ${base}"
done
