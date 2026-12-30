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
import os
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from signal_engine.market_regime.policy import RegimePolicy
from signal_engine.market_regime.provider import RegimeProvider
from signal_engine.market_regime.store import RegimeStore
from signal_engine.paper_trading.lanes import LaneBookError, opposite_side_held, paper_open_trades
from signal_engine.paper_trading.orders import (
    client_order_id,
    close_fully,
    final_entry,
    order_is_dead,
    place_order,
    require_fill_price,
    share_qty,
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


def in_manage_window(now: pd.Timestamp) -> bool:
    """Weekday regular session only. A close sent while the market is shut does not fill."""
    et = now.tz_convert(ET)
    minutes = et.hour * 60 + et.minute
    return et.weekday() <= 4 and 9 * 60 + 30 <= minutes < 16 * 60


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
        reserved = 0  # working orders this pass; they are not a filled position yet
        n = 0
        for s in week:
            if s["status"] != "TRIGGERED":
                continue
            if s["strategy"] not in self.cfg["auto_submit_strategies"]:
                self.tracker.skip_signal(s["signal_id"], "strategy not enabled for auto-submit")
                continue
            if self._record_existing_fill(s):
                taken += 1
                n += 1
                continue
            # WHY: even on Monday, a machine that slept (or a retried failed order) can surface a signal hours late.
            age, limit = _signal_age_minutes(s["triggered_at"], now), self.cfg["max_signal_age_minutes"]
            if age > limit:
                if self._entry_order_pending(s):
                    self.log(f"skip: {s['ticker']} entry order is still working; not marking it stale")
                    continue
                self.tracker.skip_signal(s["signal_id"], f"stale: signal bar is {age:.0f} min old (limit {limit})")
                self.log(f"skip: {s['ticker']} {s['direction']} — stale ({age:.0f} min old)")
                continue
            if taken + reserved >= self.cfg["max_new_positions_per_week"]:
                # Leave it TRIGGERED. A working order that never fills must not burn the slot for good.
                self.log(f"skip: {s['ticker']} — weekly position cap reached")
                continue
            intended = "short" if s.get("direction") != "long" else "long"
            try:
                paper_trades = paper_open_trades()
            except LaneBookError:
                self.log(f"skip: {s['ticker']} {s['direction']} — paper lane book unreadable")
                continue
            if opposite_side_held(
                s["ticker"], intended, paper_trades, self.tracker.get_signals(status="SUBMITTED"),
            ):
                self.log(f"skip: {s['ticker']} {s['direction']} — opposite side already open in another lane")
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
                    # Leave it TRIGGERED. A missing account or a tight pace can clear on the next poll.
                    self.log(f"skip: {s['ticker']} {s['direction']} — {reason}")
                    continue
            submitted = self._submit(s, notional, decision.size_mult)
            if not submitted:
                continue
            filled = (not isinstance(submitted, dict)) or bool(require_fill_price(submitted))
            if filled:
                taken += 1
                n += 1
            else:
                reserved += 1
            if isinstance(submitted, dict) and submitted.get("newly_sent") and self._account is not None:
                try:
                    self._account["buying_power"] = float(self._account["buying_power"]) - float(notional)
                except (KeyError, TypeError, ValueError):
                    pass
        return n

    def _entry_ids(self, signal_id: str):
        base = weekend_entry_id(signal_id)
        yield base
        for n in range(2, 9):
            yield client_order_id(base, str(n))

    def _broker_for_reconcile(self):
        """Broker when one is already open, or when paper keys are set. Tests leave both empty."""
        if self.dry_run:
            return None
        if self._broker is not None:
            return self._broker
        if not os.getenv("ALPACA_PAPER_API_KEY"):
            return None
        try:
            return self.broker
        except Exception:
            return None

    def _find_entry_order(self, signal: dict):
        broker = self._broker_for_reconcile()
        if broker is None:
            return None
        for cid in self._entry_ids(signal["signal_id"]):
            try:
                order = broker.get_order_by_client_id(cid)
            except Exception as exc:
                logger.warning("entry lookup failed for %s: %s", signal.get("ticker"), exc)
                return None
            if not order:
                return None
            if require_fill_price(order) or not order_is_dead(order):
                return order
        return None

    def _record_existing_fill(self, signal: dict) -> bool:
        order = self._find_entry_order(signal)
        price = require_fill_price(order)
        if not price:
            return False
        qty = share_qty(order)
        if qty <= 0:
            return False
        self.tracker.submit_signal(
            signal["signal_id"], qty=qty, notional=round(qty * price, 2),
            broker_trade_id=order.get("id", ""), entry_price=price,
        )
        self.log(f"recorded fill: {signal['ticker']} @ {price:.2f}")
        return True

    def _entry_order_pending(self, signal: dict) -> bool:
        """Working, or filled but not written locally yet. Either way it must not be marked stale."""
        order = self._find_entry_order(signal)
        return bool(order) and not order_is_dead(order)

    def _submit(self, s: dict, notional: float, size_mult: float):
        price = s["trigger_price"]
        if self.dry_run:
            self.log(f"[dry-run] would submit {s['direction']} {s['ticker']} ${notional:.0f}")
            return False
        sized_qty = None
        try:
            if s["direction"] != "long":
                sized_qty = int(notional // price) if price else 0
                if sized_qty < 1:
                    self.tracker.skip_signal(s["signal_id"], f"${notional:.0f} too small for 1 share at ${price:.2f}")
                    return False

            def send(cid, sized_qty=sized_qty):
                if s["direction"] == "long":
                    return self.broker.submit_market_buy(s["ticker"], notional=notional, client_order_id=cid)
                return self.broker.submit_market_short(s["ticker"], qty=sized_qty, client_order_id=cid)

            order = place_order(self.broker, send, weekend_entry_id(s["signal_id"]))
            entry = require_fill_price(order)
            if entry is None:
                if order_is_dead(order):
                    self.log(f"submit {s['ticker']}: entry order ended without a fill")
                    return False
                self.log(f"submit {s['ticker']}: order working, waiting for a fill price")
                return order
            qty = share_qty(order, notional) or sized_qty or (notional / entry)
            self.tracker.submit_signal(
                s["signal_id"], qty=float(qty or 0), notional=round(float(qty or 0) * entry, 2),
                broker_trade_id=order.get("id", ""), entry_price=entry, size_mult=size_mult,
            )
            self.log(f"submitted: {s['direction']} {s['ticker']} ${notional:.0f} (size x{size_mult})")
            return order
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
            reason = "friday_close" if flatten or self._held_from_prior_week(s, now) else None
            if reason is None:
                reason, _px = self._stop_breached(s, now)
            if reason is None:
                continue
            closed += self._close(s, reason, None)

        this_week = current_week_start(now).date().isoformat()
        for s in self.tracker.get_signals(status="TRIGGERED"):
            if s.get("week_start", "") < this_week or (flatten and s.get("week_start") == this_week):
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
        try:
            recorded = (qty, float(s.get("entry_price") or 0))
            entry = final_entry(self.broker, s.get("broker_trade_id"), *recorded)
            if entry is None:
                self.log(f"close {s['ticker']}: opening order still filling; will retry")
                return 0
            if entry != recorded:
                qty = entry[0]
                self.tracker.correct_fill(s["signal_id"], *entry)
                self.log(f"close {s['ticker']}: share count corrected {recorded[0]:g} -> {qty:g}")
            exit_price = close_fully(
                self.broker,
                lambda cid, left: self.broker.close_opened_qty(
                    s["ticker"], left, s.get("direction") or "long", client_order_id=cid,
                ),
                weekend_exit_id(s["signal_id"]),
                qty,
            )
            if exit_price is None:
                self.log(f"close {s['ticker']}: not every share has closed yet; will retry")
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
        """Friday at or after friday_close_time_et, and only while the session can fill."""
        if not in_manage_window(now):
            return False
        et = now.tz_convert(ET)
        hh, mm = (int(x) for x in self.cfg["friday_close_time_et"].split(":"))
        return et.weekday() == 4 and et.hour * 60 + et.minute >= hh * 60 + mm

    def _held_from_prior_week(self, signal: dict, now: pd.Timestamp) -> bool:
        """A position whose week already ended. Closed on the next session, not over the weekend."""
        week = signal.get("week_start") or ""
        return bool(week) and week < current_week_start(now).date().isoformat()

    def run(self, phase: str, now: Optional[pd.Timestamp] = None) -> dict:
        now = now or pd.Timestamp.now(tz="UTC")
        phases = auto_phases(now) if phase == "auto" else [phase]
        if not phases:
            self.log("nothing to do at this time")
        return {p: getattr(self, p)(now) for p in phases}
