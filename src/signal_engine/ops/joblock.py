"""One lockfile per scheduled job.

Launchd can start a second copy of a job while the first is still placing
orders (a slow scan, or a missed slot that fires on wake). The lock makes
the second copy exit without submitting anything. Different jobs use
different files, so the day-trade lane and the weekend lane can overlap.
"""

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


@contextmanager
def job_lock(name: str, lock_dir: Optional[Path] = None) -> Iterator[bool]:
    """Yield True when this process holds the lock, False when another run does.

    scripts/run_job.sh holds the lock for the whole process tree and sets
    TRADECRUMB_LOCK_HELD=1. A second flock from the engine would fail against
    that parent, so the engine skips its own lock in that case.
    """
    if os.environ.get("TRADECRUMB_LOCK_HELD") == "1":
        yield True
        return
    directory = Path(lock_dir) if lock_dir is not None else Path("data/locks")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.lock"
    handle = open(path, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        yield False
        return
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        yield True
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
