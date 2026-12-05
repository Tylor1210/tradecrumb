"""LaunchAgent schedule, job lock, and the Mac mini wrapper."""

import os
import plistlib
import stat
import subprocess
import textwrap
from pathlib import Path

import pytest

from signal_engine.ops.joblock import job_lock

ROOT = Path(__file__).resolve().parents[1]
PLIST_DIR = ROOT / "deploy" / "launchd"

QUARTER_HOURS = [(9, 30), (9, 45)] + [
    (hour, minute) for hour in range(10, 16) for minute in (0, 15, 30, 45)
]


def _load(name):
    with (PLIST_DIR / name).open("rb") as fh:
        return plistlib.load(fh)


def _slots(plist):
    return [(item["Weekday"], item["Hour"], item["Minute"]) for item in plist["StartCalendarInterval"]]


def test_quarter_hour_window_is_nine_thirty_through_fifteen_forty_five():
    assert QUARTER_HOURS[0] == (9, 30)
    assert QUARTER_HOURS[-1] == (15, 45)
    assert (9, 0) not in QUARTER_HOURS
    assert (16, 0) not in QUARTER_HOURS
    assert len(QUARTER_HOURS) == 26


def test_plists_call_the_wrapper_and_cover_the_schedule():
    scan = _load("com.tradecrumb.weekly-scan.plist")
    trigger = _load("com.tradecrumb.weekly-trigger.plist")
    manage = _load("com.tradecrumb.weekly-manage.plist")
    review = _load("com.tradecrumb.weekly-review.plist")
    live = _load("com.tradecrumb.live.plist")

    for plist in (scan, trigger, manage, review, live):
        assert plist["ProgramArguments"][0] == "__REPO_ROOT__/scripts/run_job.sh"
        assert plist["WorkingDirectory"] == "__REPO_ROOT__"
        assert plist["StandardOutPath"].startswith("__REPO_ROOT__/data/")
        assert plist["RunAtLoad"] is False
        assert "/opt/homebrew/bin/uv" not in " ".join(plist["ProgramArguments"])

    assert scan["ProgramArguments"][1:] == ["weekly-scan", "weekly-cycle", "--phase", "scan"]
    assert _slots(scan) == [(6, 10, 0)]

    assert trigger["ProgramArguments"][1:] == ["weekly-trigger", "weekly-cycle", "--phase", "trigger"]
    assert _slots(trigger) == [(1, hour, minute) for hour, minute in QUARTER_HOURS]

    assert manage["ProgramArguments"][1:] == ["weekly-manage", "weekly-cycle", "--phase", "manage"]
    assert live["ProgramArguments"][1:] == ["live", "live", "--once"]
    for day in (1, 2, 3, 4, 5):
        assert [(hour, minute) for weekday, hour, minute in _slots(manage) if weekday == day] == QUARTER_HOURS
        assert [(hour, minute) for weekday, hour, minute in _slots(live) if weekday == day] == QUARTER_HOURS
    assert all(weekday <= 5 for weekday, _h, _m in _slots(manage))

    assert review["ProgramArguments"][1:] == ["weekly-review", "weekly-cycle", "--phase", "review"]
    assert _slots(review) == [(5, 16, 30)]


def test_lock_blocks_a_second_process(tmp_path):
    held = tmp_path / "held"
    script = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        from signal_engine.ops.joblock import job_lock
        with job_lock("live", Path(sys.argv[1])) as got:
            assert got
            Path(sys.argv[2]).write_text("held")
            time.sleep(30)
        """
    )
    proc = subprocess.Popen(
        [sys_executable(), "-c", script, str(tmp_path), str(held)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    try:
        for _ in range(50):
            if held.exists():
                break
            assert proc.poll() is None
            time_sleep()
        with job_lock("live", tmp_path) as got:
            assert got is False
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def sys_executable():
    import sys
    return sys.executable


def time_sleep():
    import time
    time.sleep(0.05)


def test_wrapper_lock_is_skipped_when_already_held(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADECRUMB_LOCK_HELD", "1")
    with job_lock("live", tmp_path) as first:
        assert first
        with job_lock("live", tmp_path) as second:
            assert second


def test_run_job_loads_env_finds_uv_and_locks(tmp_path):
    home = tmp_path / "home"
    uv_dir = home / ".local" / "bin"
    uv_dir.mkdir(parents=True)
    out = tmp_path / "out"
    uv = uv_dir / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        "if [[ \"$1\" == \"python\" ]]; then exit 1; fi\n"
        "printf '%s\\n' \"KEY=$ALPACA_PAPER_API_KEY\" \"ARGS=$*\" >> \"$OUT\"\n"
        "sleep \"${SLEEP:-0}\"\n"
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    env_file = tmp_path / "repo" / ".env"
    env_file.parent.mkdir()
    env_file.write_text("ALPACA_PAPER_API_KEY=paper-key\nALPACA_PAPER_SECRET_KEY=paper-secret\n")
    (tmp_path / "repo" / "data").mkdir()

    script = ROOT / "scripts" / "run_job.sh"
    base_env = {
        "HOME": str(home),
        "PATH": "/usr/bin:/bin",
        "OUT": str(out),
        "TRADECRUMB_ROOT": str(tmp_path / "repo"),
        "TRADECRUMB_HOMEBREW_UV": str(tmp_path / "missing-uv"),
    }
    first = subprocess.Popen(
        [str(script), "live", "live", "--once"],
        env={**base_env, "SLEEP": "30"},
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        for _ in range(50):
            if out.exists():
                break
            assert first.poll() is None
            time_sleep()
        else:
            pytest.fail(first.stderr.read().decode())
        second = subprocess.run(
            [str(script), "live", "live", "--once"],
            env={**base_env, "SLEEP": "0"},
            capture_output=True,
            text=True,
        )
        assert second.returncode == 0
        assert "already running" in second.stderr
        text = out.read_text()
        assert "KEY=paper-key" in text
        assert "ARGS=run signal-engine live --once" in text
    finally:
        first.terminate()
        first.wait(timeout=5)


def test_install_writes_the_repo_path(tmp_path):
    home = tmp_path / "home"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    home.mkdir()
    uv = bindir / "uv"
    uv.write_text("#!/bin/bash\nexit 0\n")
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    launchctl = bindir / "launchctl"
    launchctl.write_text("#!/bin/bash\nexit 0\n")
    launchctl.chmod(launchctl.stat().st_mode | stat.S_IEXEC)
    env_file = ROOT / ".env"
    created = False
    if not env_file.exists():
        env_file.write_text("ALPACA_PAPER_API_KEY=\nALPACA_PAPER_SECRET_KEY=\n")
        created = True
    env = {"HOME": str(home), "PATH": f"{bindir}:/usr/bin:/bin"}
    try:
        result = subprocess.run(
            [str(ROOT / "scripts" / "install_launchd.sh")],
            env=env, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        installed = (home / "Library" / "LaunchAgents" / "com.tradecrumb.live.plist").read_text()
        assert str(ROOT) in installed
        assert "__REPO_ROOT__" not in installed
        assert "scripts/run_job.sh" in installed
        removed = subprocess.run(
            [str(ROOT / "scripts" / "uninstall_launchd.sh")],
            env=env, capture_output=True, text=True,
        )
        assert removed.returncode == 0, removed.stderr
        assert not (home / "Library" / "LaunchAgents" / "com.tradecrumb.live.plist").exists()
    finally:
        if created and env_file.exists():
            env_file.unlink()


def test_run_job_reports_a_missing_env_file(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    result = subprocess.run(
        [str(ROOT / "scripts" / "run_job.sh"), "live", "live", "--once"],
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "TRADECRUMB_ROOT": str(repo)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert ".env" in result.stderr
