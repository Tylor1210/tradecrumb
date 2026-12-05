"""Paper-account gates: monthly loss pace, weekly pause, and the scorecard.

Nothing in this module talks to a broker. Callers pass the account snapshot
and skip the order themselves. Eligibility on the scorecard is a label for a
person to read. It never places an order, paper or otherwise.

Budget rule: remaining monthly loss budget / remaining weekdays must cover
the trade. Otherwise the account can spend the whole month's loss allowance
in the first few sessions.

Pause rule: if a strategy's realized dollar P&L for the week is at or below
-50% of the capital it deployed that week, new entries stay off until
`signal-engine strategy enable <name>`.
"""

import logging
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from signal_engine.paper_trading.pnl import capital_basis, dollar_pnl

logger = logging.getLogger(__name__)

MARKET_TZ = ZoneInfo("America/New_York")

STRATEGY_COMPOSITE = "composite_day"
STRATEGY_VWAP_EMA = "vwap_ema_pullback"
KNOWN_STRATEGIES = (
    STRATEGY_COMPOSITE,
    STRATEGY_VWAP_EMA,
    "prior_week_breakout",
    "overnight_range_breakout",
    "gap_strength",
)

PAUSE_LOSS_FRACTION = 0.50
DEFAULT_MONTHLY_LOSS_FRACTION = 0.10
DEFAULT_MAX_OPEN_NOTIONAL = 20000.0

ELIGIBLE_WIN_RATE = 70.0
ELIGIBLE_PROFIT_FRACTION = 0.10
ELIGIBLE_MIN_TRADES = 20

_STATE_SQL = """
CREATE TABLE IF NOT EXISTS strategy_state (
    strategy      TEXT PRIMARY KEY,
    paused        INTEGER NOT NULL DEFAULT 0,
    paused_reason TEXT,
    paused_at     TEXT,
    updated_at    TEXT
)
"""

_MONTH_SQL = """
CREATE TABLE IF NOT EXISTS month_equity (
    month            TEXT PRIMARY KEY,
    starting_equity  REAL NOT NULL,
    recorded_at      TEXT
)
"""


def as_et(now=None) -> datetime:
    if now is None:
        return datetime.now(MARKET_TZ)
    if hasattr(now, "to_pydatetime"):
        now = now.to_pydatetime()
    if now.tzinfo is None:
        return now.replace(tzinfo=MARKET_TZ)
    return now.astimezone(MARKET_TZ)


def parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=MARKET_TZ)
    return parsed.astimezone(MARKET_TZ)


def remaining_trading_days(day: date) -> int:
    """Weekdays left in the month, including today when today is a weekday.

    Exchange holidays are not removed. The pace is a paper-account guard,
    not a calendar of sessions.
    """
    if day.month == 12:
        last = date(day.year, 12, 31)
    else:
        last = date(day.year, day.month + 1, 1) - timedelta(days=1)
    count = 0
    current = day
    while current <= last:
        if current.weekday() < 5:
            count += 1
        current += timedelta(days=1)
    return count


def week_bounds(now=None) -> tuple[datetime, datetime]:
    """Monday 00:00 ET through the next Monday, for the week containing `now`."""
    et = as_et(now)
    monday = (et - timedelta(days=et.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    return monday, monday + timedelta(days=7)


def pace_allows(remaining_budget: float, remaining_days: int, trade_notional: float) -> tuple[bool, str]:
    if remaining_days <= 0:
        return False, "no trading days left in the month"
    allowance = remaining_budget / remaining_days
    if allowance < trade_notional:
        return False, (
            f"pace: ${allowance:.2f} left per trading day is below the ${trade_notional:.2f} trade "
            f"(${remaining_budget:.2f} budget / {remaining_days} days)"
        )
    return True, ""


def is_eligible(closed_trades: int, win_rate_pct: Optional[float], pnl_dollars: float, deployed: float) -> bool:
    """Live paper only. Win rate, dollar profit, and sample size must all clear the bar."""
    if closed_trades < ELIGIBLE_MIN_TRADES or win_rate_pct is None or deployed <= 0:
        return False
    return win_rate_pct >= ELIGIBLE_WIN_RATE and pnl_dollars >= ELIGIBLE_PROFIT_FRACTION * deployed


class PaperGovernance:
    def __init__(self, trades, weekend=None, budget_cfg: Optional[dict] = None) -> None:
        self.trades = trades
        self.weekend = weekend
        self.budget = budget_cfg or {}
        self.max_open_notional = float(self.budget.get("max_open_notional") or DEFAULT_MAX_OPEN_NOTIONAL)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.trades.db_path)

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(_STATE_SQL)
            conn.execute(_MONTH_SQL)
            conn.commit()

    # ── strategy pause ────────────────────────────────────────────────────

    def get_state(self, strategy: str) -> dict:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM strategy_state WHERE strategy = ?", (strategy,)
            ).fetchone()
        if row is None:
            return {"strategy": strategy, "paused": 0, "paused_reason": None, "paused_at": None}
        return dict(row)

    def is_paused(self, strategy: str) -> bool:
        return bool(self.get_state(strategy).get("paused"))

    def pause(self, strategy: str, reason: str, now=None) -> None:
        stamp = as_et(now).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO strategy_state (strategy, paused, paused_reason, paused_at, updated_at)
                VALUES (?, 1, ?, ?, ?)
                ON CONFLICT(strategy) DO UPDATE SET
                    paused = 1, paused_reason = excluded.paused_reason,
                    paused_at = excluded.paused_at, updated_at = excluded.updated_at
                """,
                (strategy, reason, stamp, stamp),
            )
            conn.commit()
        logger.info("skip_reason=%s strategy=%s", reason, strategy)

    def enable(self, strategy: str, now=None) -> None:
        stamp = as_et(now).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO strategy_state (strategy, paused, paused_reason, paused_at, updated_at)
                VALUES (?, 0, NULL, NULL, ?)
                ON CONFLICT(strategy) DO UPDATE SET
                    paused = 0, paused_reason = NULL, paused_at = NULL, updated_at = excluded.updated_at
                """,
                (strategy, stamp),
            )
            conn.commit()

    def week_numbers(self, strategy: str, now=None, opened_after: Optional[datetime] = None) -> tuple[float, float]:
        """(capital deployed this week, realized dollar P&L of those entries)."""
        start, end = week_bounds(now)
        deployed = 0.0
        realized = 0.0
        for row in self._rows_for(strategy):
            opened = parse_ts(row.get("opened_at"))
            if opened is None or opened < start or opened >= end:
                continue
            if opened_after is not None and opened < opened_after:
                continue
            basis = capital_basis(row.get("notional"), row.get("qty"), row.get("entry_price"), row["is_short"])
            deployed += basis
            if row.get("pnl_dollars") is not None and row.get("closed"):
                realized += float(row["pnl_dollars"])
        return round(deployed, 2), round(realized, 2)

    def evaluate_pause(self, strategy: str, now=None) -> bool:
        """Pause when this week's realized P&L is <= -50% of capital deployed. Stays paused until enabled."""
        if self.is_paused(strategy):
            return True
        # A manual enable applies to losses already on the books. Only capital
        # deployed after that enable can pause the strategy again.
        state = self.get_state(strategy)
        opened_after = None
        if state.get("updated_at") and not state.get("paused"):
            opened_after = parse_ts(state.get("updated_at"))
        deployed, realized = self.week_numbers(strategy, now, opened_after=opened_after)
        if deployed <= 0:
            return False
        if realized <= -PAUSE_LOSS_FRACTION * deployed:
            self.pause(
                strategy,
                f"weekly realized P&L ${realized:.2f} is <= -50% of ${deployed:.2f} deployed",
                now,
            )
            return True
        return False

    # ── monthly budget ────────────────────────────────────────────────────

    def starting_equity(self, today: date, equity: float) -> float:
        """Equity recorded the first time this month is checked. Later calls keep that figure."""
        month = today.strftime("%Y-%m")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT starting_equity FROM month_equity WHERE month = ?", (month,)
            ).fetchone()
            if row is not None:
                return float(row[0])
            conn.execute(
                "INSERT INTO month_equity (month, starting_equity, recorded_at) VALUES (?, ?, ?)",
                (month, float(equity), datetime.now(MARKET_TZ).isoformat(timespec="seconds")),
            )
            conn.commit()
        return float(equity)

    def monthly_budget_dollars(self, equity: float, today: date) -> Optional[float]:
        configured = self.budget.get("monthly_risk_dollars")
        if configured is not None and configured != "":
            return float(configured)
        starting = self.starting_equity(today, equity)
        if starting <= 0:
            return None
        fraction = float(self.budget.get("monthly_loss_fraction") or DEFAULT_MONTHLY_LOSS_FRACTION)
        return starting * fraction

    def mtd_realized_loss(self, today: date) -> float:
        """Net realized loss this month, floored at zero when the month is profitable."""
        net = 0.0
        for row in self._all_rows():
            closed_at = parse_ts(row.get("closed_at"))
            if closed_at is None or closed_at.year != today.year or closed_at.month != today.month:
                continue
            if row.get("pnl_dollars") is None:
                continue
            net += float(row["pnl_dollars"])
        return round(max(0.0, -net), 2)

    def open_notional(self) -> float:
        total = 0.0
        for row in self._all_rows():
            if row.get("closed"):
                continue
            if row.get("status") not in {"OPEN", "SUBMITTED"}:
                continue
            total += capital_basis(row.get("notional"), row.get("qty"), row.get("entry_price"), row["is_short"])
        return round(total, 2)

    def check_budget(self, trade_notional: float, account: Optional[dict], now=None) -> tuple[bool, str]:
        if trade_notional <= 0:
            return False, "trade size is not positive"
        if not account:
            return False, "account equity and buying power are unavailable"
        try:
            equity = float(account["equity"])
            buying_power = float(account["buying_power"])
        except (KeyError, TypeError, ValueError):
            return False, "account equity and buying power are unavailable"
        if equity <= 0:
            return False, "account equity is not positive"
        if buying_power < trade_notional:
            return False, f"buying power ${buying_power:.2f} is below the ${trade_notional:.2f} trade"
        if equity < trade_notional:
            return False, f"equity ${equity:.2f} is below the ${trade_notional:.2f} trade"
        open_notional = self.open_notional()
        if open_notional + trade_notional > self.max_open_notional:
            return False, (
                f"open notional ${open_notional:.2f} plus ${trade_notional:.2f} exceeds "
                f"max open notional ${self.max_open_notional:.2f}"
            )
        today = as_et(now).date()
        budget = self.monthly_budget_dollars(equity, today)
        if budget is None:
            return False, "monthly loss budget is not configured"
        remaining = budget - self.mtd_realized_loss(today)
        allowed, reason = pace_allows(remaining, remaining_trading_days(today), trade_notional)
        return allowed, reason

    def gate(self, strategy: str, trade_notional: float, account: Optional[dict], now=None) -> tuple[bool, str]:
        """True when a new entry is allowed. On False, `skip_reason` is logged and returned."""
        self.evaluate_pause(strategy, now)
        if self.is_paused(strategy):
            reason = self.get_state(strategy).get("paused_reason") or "strategy paused"
            reason = f"strategy paused: {reason}"
            logger.info("skip_reason=%s strategy=%s", reason, strategy)
            return False, reason
        allowed, reason = self.check_budget(trade_notional, account, now)
        if not allowed:
            logger.info("skip_reason=%s strategy=%s", reason, strategy)
        return allowed, reason

    # ── scorecard ─────────────────────────────────────────────────────────

    def strategy_names(self) -> list[str]:
        names = list(KNOWN_STRATEGIES)
        for row in self._all_rows():
            name = row.get("strategy")
            if name and name not in names:
                names.append(name)
        with self._connect() as conn:
            for (name,) in conn.execute("SELECT strategy FROM strategy_state"):
                if name not in names:
                    names.append(name)
        return names

    def live_stats(self, strategy: str) -> dict:
        closed = [r for r in self._rows_for(strategy) if r.get("closed") and r.get("outcome_pct") is not None]
        pnls = [float(r["pnl_dollars"]) for r in closed if r.get("pnl_dollars") is not None]
        deployed = 0.0
        for row in closed:
            deployed += capital_basis(row.get("notional"), row.get("qty"), row.get("entry_price"), row["is_short"])
        wins = sum(1 for row in closed if float(row["outcome_pct"]) > 0)
        count = len(closed)
        win_rate = round(wins / count * 100.0, 2) if count else None
        pnl = round(sum(pnls), 2)
        deployed = round(deployed, 2)
        ret = round(pnl / deployed * 100.0, 2) if deployed else None
        return {
            "strategy": strategy,
            "closed_trades": count,
            "win_rate_pct": win_rate,
            "pnl_dollars": pnl,
            "deployed": deployed,
            "return_on_capital_pct": ret,
            "paused": self.is_paused(strategy),
            "eligible": is_eligible(count, win_rate, pnl, deployed),
        }

    def build_scorecard(self, now=None, backtest: Optional[list] = None) -> dict:
        et = as_et(now)
        return {
            "as_of": et.date().isoformat(),
            "strategies": [self.live_stats(name) for name in self.strategy_names()],
            "backtest": list(backtest or []),
        }

    def render_scorecard(self, report: dict) -> str:
        lines = [
            f"# Weekly scorecard — {report['as_of']}",
            "",
            "LIVE PAPER ONLY. This report reads the paper trade log. It does not place orders.",
            "Nothing in this system submits a real-money order. "
            "\"Eligible for real-money review\" is a label for a person to read.",
            "",
            "## Live paper results",
            "",
            "Closed paper trades only. The eligibility column uses only this table.",
            "",
            "| Strategy | Closed trades | Win rate | Dollar P&L | Deployed | Return on capital | Paused | Eligible for real-money review |",
            "|---|---:|---:|---:|---:|---:|:---:|:---:|",
        ]
        for row in report["strategies"]:
            win = "n/a" if row["win_rate_pct"] is None else f"{row['win_rate_pct']:.2f}%"
            ret = "n/a" if row["return_on_capital_pct"] is None else f"{row['return_on_capital_pct']:.2f}%"
            lines.append(
                f"| {row['strategy']} | {row['closed_trades']} | {win} | ${row['pnl_dollars']:,.2f} "
                f"| ${row['deployed']:,.2f} | {ret} | {'yes' if row['paused'] else 'no'} "
                f"| {'yes' if row['eligible'] else 'no'} |"
            )
        lines += [
            "",
            "Eligible for real-money review only when all three are true on the live paper rows above: "
            f"win rate >= {ELIGIBLE_WIN_RATE:.0f}%, dollar profit >= {ELIGIBLE_PROFIT_FRACTION * 100:.0f}% of deployed capital, "
            f"and at least {ELIGIBLE_MIN_TRADES} closed trades.",
            "",
            "## Backtest (not used for eligibility)",
            "",
            "Backtest results are simulations. They are not live paper trades. "
            "They never count toward the review gate above, even when the simulated win rate is high.",
            "",
        ]
        backtest = report.get("backtest") or []
        if not backtest:
            lines.append("No backtest snapshot is attached to this scorecard.")
        else:
            lines += [
                "| Strategy | Note |",
                "|---|---|",
            ]
            for item in backtest:
                lines.append(f"| {item.get('strategy', '')} | {item.get('note', '')} |")
        lines.append("")
        return "\n".join(lines)

    def write_scorecard(self, now=None, out_dir: Path = Path("reports/weekly"), backtest: Optional[list] = None) -> Path:
        report = self.build_scorecard(now, backtest=backtest)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{report['as_of']}-scorecard.md"
        path.write_text(self.render_scorecard(report))
        return path

    def list_strategies(self, now=None) -> list[dict]:
        rows = []
        for name in self.strategy_names():
            state = self.get_state(name)
            deployed, realized = self.week_numbers(name, now)
            rows.append({
                "strategy": name,
                "paused": bool(state.get("paused")),
                "paused_reason": state.get("paused_reason"),
                "week_deployed": deployed,
                "week_pnl_dollars": realized,
            })
        return rows

    # ── row adapters ──────────────────────────────────────────────────────

    def _all_rows(self) -> list[dict]:
        rows = [self._from_trade(t) for t in self.trades.get_closed_trades()]
        rows += [self._from_trade(t) for t in self.trades.get_open_trades()]
        if self.weekend is not None:
            for status in ("SUBMITTED", "CLOSED"):
                rows += [self._from_weekend(s) for s in self.weekend.get_signals(status=status)]
        return rows

    def _rows_for(self, strategy: str) -> list[dict]:
        return [r for r in self._all_rows() if r.get("strategy") == strategy]

    @staticmethod
    def _from_trade(trade: dict) -> dict:
        is_short = trade.get("recommendation") == "SHORT"
        pnl = trade.get("pnl_dollars")
        if pnl is None and trade.get("outcome_pct") is not None:
            pnl = dollar_pnl(
                trade.get("notional"), trade.get("outcome_pct"),
                trade.get("qty"), trade.get("entry_price"), is_short,
            )
        closed = trade.get("status") == "CLOSED"
        return {
            "strategy": trade.get("strategy") or STRATEGY_COMPOSITE,
            "status": trade.get("status"),
            "closed": closed,
            "opened_at": trade.get("entry_date"),
            "closed_at": trade.get("exit_date"),
            "notional": trade.get("notional"),
            "qty": trade.get("qty"),
            "entry_price": trade.get("entry_price"),
            "is_short": is_short,
            "outcome_pct": trade.get("outcome_pct"),
            "pnl_dollars": pnl,
        }

    @staticmethod
    def _from_weekend(signal: dict) -> dict:
        is_short = signal.get("direction") == "short"
        pnl = signal.get("pnl_dollars")
        if pnl is None and signal.get("outcome_pct") is not None:
            pnl = dollar_pnl(
                signal.get("notional"), signal.get("outcome_pct"),
                signal.get("qty"), signal.get("entry_price"), is_short,
            )
        closed = signal.get("status") == "CLOSED"
        return {
            "strategy": signal.get("strategy"),
            "status": signal.get("status"),
            "closed": closed,
            "opened_at": signal.get("submitted_at") or signal.get("triggered_at"),
            "closed_at": signal.get("exit_date") or signal.get("closed_at"),
            "notional": signal.get("notional"),
            "qty": signal.get("qty"),
            "entry_price": signal.get("entry_price"),
            "is_short": is_short,
            "outcome_pct": signal.get("outcome_pct"),
            "pnl_dollars": pnl,
        }


def build_governance(budget_cfg: Optional[dict] = None, trade_db: Optional[Path] = None, weekend_db: Optional[Path] = None):
    from signal_engine.paper_trading.tracker import DEFAULT_DB_PATH, TradeTracker
    from signal_engine.weekend_swing.tracker import DEFAULT_DB_PATH as WEEKEND_DB
    from signal_engine.weekend_swing.tracker import WeekendSwingTracker

    trades = TradeTracker(Path(trade_db) if trade_db else DEFAULT_DB_PATH)
    weekend = WeekendSwingTracker(Path(weekend_db) if weekend_db else WEEKEND_DB)
    return PaperGovernance(trades, weekend, budget_cfg or {})
