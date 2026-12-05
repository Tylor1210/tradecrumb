#!/bin/bash
# Run one paper-trading job from launchd.
#
# launchd does not load a shell profile or the repo .env, and its PATH does
# not include the user-installed uv. This wrapper cds to the repo, exports
# .env, holds a lock so a second copy of the same job cannot submit orders,
# and execs uv.
#
# Usage: scripts/run_job.sh <job-name> <signal-engine args...>
#   scripts/run_job.sh live live --once
#   scripts/run_job.sh weekly-scan weekly-cycle --phase scan
set -euo pipefail

ROOT="${TRADECRUMB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

if [[ $# -lt 2 ]]; then
  echo "usage: scripts/run_job.sh <job-name> <signal-engine args...>" >&2
  exit 2
fi

JOB_NAME="$1"
shift
case "$JOB_NAME" in
  *[!A-Za-z0-9_-]*)
    echo "invalid job name: $JOB_NAME" >&2
    exit 2
    ;;
esac

if [[ ! -f "$ROOT/.env" ]]; then
  echo "missing $ROOT/.env — copy .env.example and fill in the paper keys" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source "$ROOT/.env"
set +a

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

mkdir -p "$ROOT/data/locks"
LOCK="$ROOT/data/locks/${JOB_NAME}.lock"

PY=""
if PY="$("$UV_BIN" python find 2>/dev/null)" && [[ -n "$PY" && -x "$PY" ]]; then
  :
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "no python interpreter available to hold the job lock" >&2
  exit 1
fi

# The engine also locks, but a second flock against this parent would fail
# and the job would skip itself. The flag tells it the wrapper already holds it.
export TRADECRUMB_LOCK_HELD=1

exec "$PY" -c '
import fcntl, os, sys
lock_path = sys.argv[1]
cmd = sys.argv[2:]
fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print(os.path.basename(lock_path) + ": already running, skipping this overlap", file=sys.stderr)
    raise SystemExit(0)
os.set_inheritable(fd, True)
os.execvp(cmd[0], cmd)
' "$LOCK" "$UV_BIN" run signal-engine "$@"
