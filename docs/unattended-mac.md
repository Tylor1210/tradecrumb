# Unattended paper trading on the Mac mini

Paper trading only. The broker hardcodes `paper=True`. These jobs never send a real-money order.

The checkout on the mini is `/Users/admin/Projects/tradecrumb`. `uv` is installed for the `admin` user at `/Users/admin/.local/bin/uv` (not Homebrew). LaunchAgents do not load a shell profile, so each job runs through `scripts/run_job.sh`, which:

1. cds to the repo
2. sources the gitignored `.env` in the repo root
3. finds `uv` with `command -v uv`, then `~/.local/bin/uv`, then `/opt/homebrew/bin/uv`
4. takes a lock under `data/locks/` so a second copy of the same job exits without sending orders
5. runs `uv run signal-engine ...`

## One-time machine setup

Stay awake, and come back after a power loss. Display sleep is fine; system sleep is not.

```bash
sudo pmset -a sleep 0 disksleep 0 displaysleep 10
sudo pmset -a autorestart 1
pmset -g
```

`autorestart 1` is "Start up automatically after a power failure".

These are LaunchAgents, so they run when the `admin` user is logged in. Turn on automatic login for that user, or the jobs wait until someone logs in after a reboot.

`StartCalendarInterval` runs a missed job once after the Mac wakes or boots. It does not replay every skipped 15-minute slot. Each phase is safe to run late or twice:

- `scan` runs Saturday and Sunday, and on Monday before the close if Saturday was missed
- `trigger` submits only during Monday 09:30–16:00 US Eastern. Outside that window it exits without orders. If Monday has no saved scan, the trigger runs the scan first
- `manage` checks stops during the weekday session and flattens Friday positions from 15:45 Eastern, while the market can still fill. A flatten missed because the Mac was asleep is sent on the next weekday session, not over the weekend
- `review` runs Friday after the close, or on the weekend
- `live --once` skips outside regular hours, and the 15:45 run closes the day's intraday positions. When `rsi2_pullback` is enabled, that same run checks RSI(2) first, while 15:45-15:55 ET is still open, and then retries the day-trade closes. A multi-day SPY or QQQ position stays open through the flatten and exits on its own rules

## Keys

```bash
cd /Users/admin/Projects/tradecrumb
cp .env.example .env
```

Fill these in `.env`. Leave them blank in the example file. Do not commit `.env`.

| Variable | Used for |
|---|---|
| `ALPACA_PAPER_API_KEY` | Paper orders |
| `ALPACA_PAPER_SECRET_KEY` | Paper orders |
| `ALPACA_API_KEY` | Market data |
| `ALPACA_SECRET_KEY` | Market data |

Paper order keys are the Alpaca paper account, not the live brokerage account.

## Install and remove

```bash
cd /Users/admin/Projects/tradecrumb
uv sync
scripts/install_launchd.sh
```

The script copies `deploy/launchd/*.plist` into `~/Library/LaunchAgents`, replaces the `__REPO_ROOT__` placeholder with this checkout, and loads them with `launchctl bootstrap` (or `launchctl load` if bootstrap is unavailable). Stdout and stderr go to `data/launchd-*.log`.

```bash
scripts/uninstall_launchd.sh
```

## Schedule (US Eastern, machine clock)

| Job | When | Command |
|---|---|---|
| `weekly-scan` | Saturday 10:00 | `weekly-cycle --phase scan` |
| `weekly-trigger` | Monday 09:30–15:45, every 15 min | `weekly-cycle --phase trigger` |
| `weekly-manage` | Monday–Friday 09:30–15:45, every 15 min | `weekly-cycle --phase manage` |
| `weekly-review` | Friday 16:30 | `weekly-cycle --phase review` |
| `live` | Monday–Friday 09:30–15:45, every 15 min | `live --once` |

## After it has been running

```bash
cd /Users/admin/Projects/tradecrumb
uv run signal-engine strategy list
uv run signal-engine strategy enable <name>
uv run signal-engine scorecard
```

`strategy list` shows the weekly dollar pause. A strategy whose realized P&L for the week is at or below -50% of the capital it deployed that week stops opening new trades until `strategy enable`. Open positions are still managed.

`scorecard` writes `reports/weekly/<date>-scorecard.md`. The live-paper table is the only input to "eligible for real-money review" (win rate at least 70%, dollar profit at least 10% of deployed capital, and at least 20 closed trades). Backtest numbers, when present, are in a separate section and do not count. The command does not place an order.
