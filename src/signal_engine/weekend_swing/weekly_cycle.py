"""
Weekly paper-trading cycle: the automation that runs the weekend-swing lane
end to end, every week, on the Alpaca PAPER account only.

  scan     (Sat/Sun)      regime snapshot + weekend shortlist saved
  trigger  (Mon session)  check shortlist for triggers, apply regime policy, auto-submit paper orders
  manage   (Mon-Fri, polled) enforce stops, close everything at Friday 15:45 ET, expire stale signals
  review   (Fri eve/Sat)  weekly review report (what worked, what we skipped, what we're missing)

Called by: cli.py (`weekly-cycle`), meant to be run from cron (see CRON_LINES).
Depends on: monitor, tracker, review, market_regime, paper_trading.broker.

CONSTRAINT: paper only. The broker class hardcodes paper=True; nothing here
may construct any other trading client.

WHY stops are enforced here: Alpaca market orders are sent without a stop leg
and the old flow never watched the stop, so a "stopped out" trade just kept
running. `manage` polls and closes at market when the stop is breached, so the
live paper results match what the backtest assumes (stop-or-Friday-close).
GOTCHA: polling means the fill can be worse than the stop price; the recorded
exit is the broker's fill, not the stop level.
"""

import logging
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from signal_engine.market_regime.policy import RegimePolicy
from signal_engine.market_regime.provider import RegimeProvider
from signal_engine.market_regime.store import RegimeStore
from signal_engine.paper_trading.orders import (
    require_fill_price,
    submit_or_load,
    weekend_entry_id,
    weekend_exit_id,
)
from signal_engine.weekend_swing.monitor import check_candidate_trigger

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

CRON_LINES = """\
# signal-engine weekly paper-trading cycle (times are machine-local; assumes US Eastern)
# Replace /path/to/tradecrumb with the repo root.
0 10 * * 6     cd /path/to/tradecrumb && uv run signal-engine weekly-cycle --phase scan   >> data/weekly_cycle.log 2>&1
*/15 9-15 * * 1   cd /path/to/tradecrumb && uv run signal-engine weekly-cycle --phase trigger >> data/weekly_cycle.log 2>&1
*/15 9-15 * * 1-5 cd /path/to/tradecrumb && uv run signal-engine weekly-cycle --phase manage  >> data/weekly_cycle.log 2>&1
30 16 * * 5    cd /path/to/tradecrumb && uv run signal-engine weekly-cycle --phase review  >> data/weekly_cycle.log 2>&1
"""

DEFAULT_CYCLE_CFG = {
    "auto_submit": True,
    # Strategy 2 is excluded by default: 95% of its 107 backtested trades were stopped out
    # (stop = far edge of a tiny range). Its signals are still logged and scored as what-ifs.
    "auto_submit_strategies": ["prior_week_breakout", "gap_strength"],
    "max_new_positions_per_week": 10,
    # Age is measured from the signal bar's START: a 15-min bar closes 15 min later and
    # polling adds up to another 15, so 45 leaves one missed poll of slack.
    "max_signal_age_minutes": 45,
    "friday_close_time_et": "15:45",
}


def current_week_start(now: pd.Timestamp) -> pd.Timestamp:
    """Monday (UTC midnight) of the week containing `now`; weekend dates map to the *upcoming* Monday."""
    d = now.tz_convert(ET).normalize().tz_localize(None)
    if d.weekday() >= 5:
        d += pd.Timedelta(days=7 - d.weekday())
    else:
        d -= pd.Timedelta(days=d.weekday())
    return pd.Timestamp(d.date(), tz="UTC")


def previous_week_start(now: pd.Timestamp) -> pd.Timestamp:
    """Monday of the week that is ending/just ended (Sat/Sun -> the Monday just gone)."""
    d = now.tz_convert(ET).normalize().tz_localize(None)
    d -= pd.Timedelta(days=d.weekday())
    return pd.Timestamp(d.date(), tz="UTC")


def in_monday_session(now: pd.Timestamp) -> bool:
    """True only during Monday's regular session, 09:30 up to (not including) 16:00 ET."""
    et = now.tz_convert(ET)
    return et.weekday() == 0 and 9 * 60 + 30 <= et.hour * 60 + et.minute < 16 * 60


def in_scan_window(now: pd.Timestamp) -> bool:
    """Saturday, Sunday, or Monday before the close (catch-up if the Mac was asleep)."""
    et = now.tz_convert(ET)
    if et.weekday() >= 5:
        return True
    return et.weekday() == 0 and et.hour * 60 + et.minute < 16 * 60


def weekend_flatten_due(now: pd.Timestamp) -> bool:
    """Friday from 15:45 ET on, plus Saturday and Sunday so a late wake still flattens."""
    et = now.tz_convert(ET)
    minutes = et.hour * 60 + et.minute
    if et.weekday() == 4 and minutes >= 15 * 60 + 45:
        return True
    return et.weekday() >= 5


def in_manage_window(now: pd.Timestamp) -> bool:
    """Weekday session for stops, or the Friday-flatten window including a late weekend run."""
    et = now.tz_convert(ET)
    minutes = et.hour * 60 + et.minute
    in_session = et.weekday() <= 4 and 9 * 60 + 30 <= minutes < 16 * 60
    return in_session or weekend_flatten_due(now)


def in_review_window(now: pd.Timestamp) -> bool:
    """Friday after the close, Saturday, or Sunday."""
    et = now.tz_convert(ET)
    if et.weekday() == 4 and et.hour * 60 + et.minute >= 16 * 60:
        return True
    return et.weekday() >= 5


def _signal_age_minutes(triggered_at: str, now: pd.Timestamp) -> float:
    fired = pd.Timestamp(triggered_at)
    fired = fired.tz_localize("UTC") if fired.tzinfo is None else fired  # bar timestamps are UTC
    return (now - fired).total_seconds() / 60


def auto_phases(now: pd.Timestamp) -> list:
    """Which phases make sense right now (ET). Idempotent, so over-selecting is harmless."""
    et = now.tz_convert(ET)
    wd, hm = et.weekday(), et.hour * 60 + et.minute
    market_open = 9 * 60 + 30 <= hm <= 16 * 60
    if wd >= 5:
        return ["scan"] + (["review"] if wd == 5 else [])
    phases = []
    if wd == 0 and market_open:
        phases.append("trigger")
    if market_open:
        phases.append("manage")
    if wd == 4 and hm > 16 * 60:
        phases.append("review")
    return phases


_AUTO = object()


class WeeklyCycle:
    def __init__(
        self, ws_cfg, rg_cfg, alpaca, finnhub, bar_store, tracker,
        dry_run=False, log=print, budget_cfg=None, governance=_AUTO,
    ) -> None:
        self.ws_cfg, self.rg_cfg = ws_cfg, rg_cfg
        self.alpaca, self.finnhub, self.bar_store = alpaca, finnhub, bar_store
        self.tracker = tracker
        self.dry_run = dry_run
        self.log = log
        self.cfg = {**DEFAULT_CYCLE_CFG, **ws_cfg.get("weekly_cycle", {})}
        self.budget_cfg = budget_cfg or {}
        self.policy = RegimePolicy(rg_cfg)
        self.regime_store = RegimeStore()
        self._broker = None
        self._account = None
        self._account_checked = False
        if governance is _AUTO:
            from signal_engine.paper_trading.governance import build_governance
            self.governance = build_governance(self.budget_cfg)
        else:
            self.governance = governance

    @property
    def broker(self):
        if self._broker is None:
            from signal_engine.paper_trading.broker import PaperTradingBroker
            self._broker = PaperTradingBroker()
        return self._broker

    # ── regime ──────────────────────────────────────────────────────────────

    def regime_snapshot(self, when: pd.Timestamp, breadth: Optional[list] = None):
        """Regime using only bars before `when`, saved to the regime history."""
        from signal_engine.cli import _cached_universe  # same breadth universe as `regime` / the study

        provider = RegimeProvider(self.rg_cfg, self.bar_store, breadth or _cached_universe(self.ws_cfg))
        regime = provider.as_of(when)
        if regime is not None:
            self.regime_store.save(regime)
        return regime

    # ── phases ──────────────────────────────────────────────────────────────

    def _account_snapshot(self):
        if self._account_checked:
            return self._account
        self._account_checked = True
        try:
            self._account = self.broker.get_account()
        except Exception as exc:
            self.log(f"account check failed: {exc}")
            self._account = None
        return self._account

    def scan(self, now: pd.Timestamp) -> dict:
        from signal_engine.weekend_swing.scan import build_weekend_watchlist

        if not in_scan_window(now):
            self.log("scan: outside the weekend / Monday catch-up window — skipping")
            return {"candidates": 0, "skipped": "outside scan window"}

        week_start = current_week_start(now)
        regime = self.regime_snapshot(now + pd.Timedelta(days=1))
        wl = build_weekend_watchlist(self.ws_cfg, self.alpaca, self.finnhub, self.bar_store, week_start)
        self.tracker.save_scan_results(week_start.date().isoformat(), wl["candidates"])
        self.log(f"scan: week {week_start.date()} — {len(wl['candidates'])} candidates from {wl['universe_size']} tickers")
        if regime:
            for line in regime.summary:
                self.log(f"  regime: {line}")
        return {"candidates": len(wl["candidates"])}

    def trigger(self, now: pd.Timestamp) -> dict:
        from signal_engine.weekend_swing.weekend_swing_signals import (
            GapStrengthStrategy, OvernightRangeBreakoutStrategy, PriorWeekBreakoutStrategy,
        )

        # CONSTRAINT: orders are market orders at the current price, so a Monday signal found on
        # a later day (or queued after the close) would fill far from its trigger and stop levels.
        if not in_monday_session(now):
            self.log("trigger: outside Monday's session (09:30-16:00 ET) — nothing checked or submitted")
            return {"new": 0}
        week_start = current_week_start(now)
        ws_str = week_start.date().isoformat()

        candidates = self.tracker.get_scan_results(ws_str)
        if not candidates:
            # A Mac that slept through Saturday still gets this week's list,
            # but only while Monday's session is open (the caller already checked).
            self.log("trigger: no saved scan for this week — running the missed scan now")
            self.scan(now)
            candidates = self.tracker.get_scan_results(ws_str)
            if not candidates:
                self.log("trigger: scan produced no candidates")
                return {"new": 0}

        from signal_engine.weekend_swing.earnings import get_earnings_exclusions
        earnings = get_earnings_exclusions(self.finnhub, week_start, week_start + pd.Timedelta(days=4))
        strategies = {
            "prior_week_breakout": PriorWeekBreakoutStrategy(self.ws_cfg),
            "overnight_range_breakout": OvernightRangeBreakoutStrategy(self.ws_cfg),
            "gap_strength": GapStrengthStrategy(self.ws_cfg),
        }
        existing = {(s["ticker"], s["strategy"]) for s in self.tracker.get_week_signals(ws_str)}
        regime = self.regime_snapshot(week_start)  # point-in-time: only bars before Monday
        regime_dict = regime.to_dict() if regime else None

        new_ids = []
        for c in candidates:
            if (c["ticker"], c["strategy"]) in existing:
                continue
            try:
                signal = check_candidate_trigger(c, strategies, self.bar_store, week_start, earnings, now)
            except Exception as exc:
                logger.warning("trigger check failed for %s/%s: %s", c["ticker"], c["strategy"], exc)
                continue
            if signal is None:
                continue
            sid = self.tracker.log_triggered_signal(signal, ws_str, regime=regime_dict)
            existing.add((c["ticker"], c["strategy"]))
            new_ids.append(sid)
            self.log(f"trigger: {signal.ticker} {signal.strategy} {signal.direction.upper()} "
                     f"@ {signal.entry_price:.2f} stop {signal.stop_price:.2f}")

        submitted = self._auto_submit(ws_str, now) if self.cfg["auto_submit"] else 0
        return {"new": len(new_ids), "submitted": submitted}

    def _auto_submit(self, ws_str: str, now: pd.Timestamp) -> int:
        trade_size = self.ws_cfg.get("execution", {}).get("fixed_trade_size", 1000.0)
        week = self.tracker.get_week_signals(ws_str)
        taken = sum(1 for s in week if s["status"] in ("SUBMITTED", "CLOSED"))
        n = 0
        for s in week:
            if s["status"] != "TRIGGERED":
                continue
            if s["strategy"] not in self.cfg["auto_submit_strategies"]:
                self.tracker.skip_signal(s["signal_id"], "strategy not enabled for auto-submit")
                continue
            # WHY: even on Monday, a machine that slept (or a retried failed order) can surface a signal hours late.
            age, limit = _signal_age_minutes(s["triggered_at"], now), self.cfg["max_signal_age_minutes"]
            if age > limit:
                self.tracker.skip_signal(s["signal_id"], f"stale: signal bar is {age:.0f} min old (limit {limit})")
                self.log(f"skip: {s['ticker']} {s['direction']} — stale ({age:.0f} min old)")
                continue
            if taken >= self.cfg["max_new_positions_per_week"]:
                self.tracker.skip_signal(s["signal_id"], "weekly position cap reached")
                continue
            import json as _json
            decision = self.policy.evaluate(s["direction"], _json.loads(s["regime_json"]) if s.get("regime_json") else None)
            if not decision.allow:
                self.tracker.skip_signal(s["signal_id"], f"regime policy: {decision.reason}")
                self.log(f"skip: {s['ticker']} {s['direction']} — {decision.reason}")
                continue
            notional = trade_size * decision.size_mult
            if self.governance is not None and not self.dry_run:
                allowed, reason = self.governance.gate(s["strategy"], notional, self._account_snapshot(), now)
                if not allowed:
                    self.tracker.skip_signal(s["signal_id"], reason)
                    self.log(f"skip: {s['ticker']} {s['direction']} — {reason}")
                    continue
            if self._submit(s, notional, decision.size_mult):
                taken += 1
                n += 1
        return n

    def _submit(self, s: dict, notional: float, size_mult: float) -> bool:
        price = s["trigger_price"]
        if self.dry_run:
            self.log(f"[dry-run] would submit {s['direction']} {s['ticker']} ${notional:.0f}")
            return False
        cid = weekend_entry_id(s["signal_id"])
        try:
            if s["direction"] == "long":
                order = submit_or_load(
                    self.broker,
                    lambda: self.broker.submit_market_buy(s["ticker"], notional=notional, client_order_id=cid),
                    cid,
                )
                sized_qty = None
            else:
                sized_qty = int(notional // price) if price else 0
                if sized_qty < 1:
                    self.tracker.skip_signal(s["signal_id"], f"${notional:.0f} too small for 1 share at ${price:.2f}")
                    return False
                order = submit_or_load(
                    self.broker,
                    lambda: self.broker.submit_market_short(s["ticker"], qty=sized_qty, client_order_id=cid),
                    cid,
                )
            entry = require_fill_price(order)
            if entry is None:
                self.log(f"submit {s['ticker']}: no fill price yet; not recording a zero entry")
                return False
            qty = order.get("qty") or sized_qty or (notional / entry)
            self.tracker.submit_signal(
                s["signal_id"], qty=float(qty or 0), notional=round(float(qty or 0) * entry, 2),
                broker_trade_id=order.get("id", ""), entry_price=entry, size_mult=size_mult,
            )
            self.log(f"submitted: {s['direction']} {s['ticker']} ${notional:.0f} (size x{size_mult})")
            return True
        except Exception as exc:
            logger.error("submit failed for %s: %s", s["ticker"], exc)
            self.log(f"submit FAILED {s['ticker']}: {exc}")
            return False

    def manage(self, now: pd.Timestamp) -> dict:
        """Close positions whose stop was breached; close all at Friday 15:45 ET; expire stale signals."""
        if not in_manage_window(now):
            self.log("manage: outside market hours — skipping")
            return {"closed": 0, "skipped": "outside market hours"}
        flatten = self._flatten_due(now)
        closed = 0
        for s in self.tracker.get_signals(status="SUBMITTED"):
            reason = "friday_close" if flatten else None
            if reason is None:
                reason, _px = self._stop_breached(s, now)
            if reason is None:
                continue
            closed += self._close(s, reason, None)

        if flatten:
            week = previous_week_start(now) if now.tz_convert(ET).weekday() >= 5 else current_week_start(now)
            for s in self.tracker.get_week_signals(week.date().isoformat()):
                if s["status"] == "TRIGGERED":
                    self.tracker.expire_signal(s["signal_id"])
        if closed:
            self.log(f"manage: closed {closed} position(s)")
        return {"closed": closed}

    def _stop_breached(self, s: dict, now: pd.Timestamp):
        # submitted_at is stored naive in machine-local time (datetime.now()).
        start = pd.Timestamp(datetime.fromisoformat(s["submitted_at"]).astimezone(ZoneInfo("UTC")))
        bars = self.bar_store.get_bars(s["ticker"], "5Min", start, now)
        if bars.empty:
            return None, None
        if s["direction"] == "long" and float(bars["low"].min()) <= s["stop_price"]:
            return "stopped_out", None
        if s["direction"] == "short" and float(bars["high"].max()) >= s["stop_price"]:
            return "stopped_out", None
        return None, None

    def _close(self, s: dict, reason: str, px: Optional[float]) -> int:
        if self.dry_run:
            self.log(f"[dry-run] would close {s['ticker']} ({reason})")
            return 0
        qty = float(s.get("qty") or 0)
        if qty <= 0:
            self.log(f"close {s['ticker']}: no lane qty recorded; not flattening the symbol")
            return 0
        cid = weekend_exit_id(s["signal_id"])
        try:
            order = submit_or_load(
                self.broker,
                lambda: self.broker.close_opened_qty(
                    s["ticker"], qty, s.get("direction") or "long", client_order_id=cid,
                ),
                cid,
            )
            exit_price = require_fill_price(order)
            if exit_price is None:
                self.log(f"close {s['ticker']}: no fill price yet; will retry")
                return 0
            out = self.tracker.close_signal(s["signal_id"], exit_price=exit_price, exit_reason=reason)
            self.log(f"closed: {s['ticker']} {reason} {out:+.2f}%")
            if self.governance is not None and s.get("strategy"):
                self.governance.evaluate_pause(s["strategy"])
            return 1
        except Exception as exc:
            # Typically "position not found": entry hasn't filled yet. Retry next poll.
            logger.warning("close failed for %s: %s", s["ticker"], exc)
            return 0

    def review(self, now: pd.Timestamp) -> dict:
        from signal_engine.weekend_swing.review import build_review, save_review

        if not in_review_window(now):
            self.log("review: outside the Friday-after-close / weekend window — skipping")
            return {"skipped": "outside review window"}

        scorecard_path = None
        if self.governance is not None:
            try:
                scorecard_path = self.governance.write_scorecard(now=now)
                self.log(f"scorecard: written to {scorecard_path}")
            except Exception as exc:
                self.log(f"scorecard failed: {exc}")

        week_start = previous_week_start(now)
        review = build_review(self.tracker, self.bar_store, self.regime_store, week_start, self.rg_cfg, self.ws_cfg)
        path = save_review(review)
        self.log(f"review: written to {path}")
        for f in review["findings"]:
            self.log(f"  - {f}")
        return {"path": str(path), "scorecard": str(scorecard_path) if scorecard_path else None}

    def _flatten_due(self, now: pd.Timestamp) -> bool:
        """Friday at or after friday_close_time_et, or a Saturday/Sunday catch-up."""
        et = now.tz_convert(ET)
        if et.weekday() >= 5:
            return True
        hh, mm = (int(x) for x in self.cfg["friday_close_time_et"].split(":"))
        return et.weekday() == 4 and et.hour * 60 + et.minute >= hh * 60 + mm

    def run(self, phase: str, now: Optional[pd.Timestamp] = None) -> dict:
        now = now or pd.Timestamp.now(tz="UTC")
        phases = auto_phases(now) if phase == "auto" else [phase]
        if not phases:
            self.log("nothing to do at this time")
        return {p: getattr(self, p)(now) for p in phases}
