"""Weekly dollar loss pauses a strategy until it is re-enabled by hand."""

from datetime import datetime
from zoneinfo import ZoneInfo

from signal_engine.paper_trading.governance import PaperGovernance
from signal_engine.paper_trading.tracker import TradeTracker
from signal_engine.weekend_swing.tracker import WeekendSwingTracker

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 2, 15, 0, tzinfo=ET)  # Wednesday; week starts Nov 30
ACCOUNT = {"equity": 100_000.0, "buying_power": 100_000.0}


def _gov(tmp_path):
    trades = TradeTracker(tmp_path / "paper.db")
    weekend = WeekendSwingTracker(tmp_path / "weekend.db")
    gov = PaperGovernance(trades, weekend, {"monthly_risk_dollars": 100_000, "max_open_notional": 20000})
    return gov, trades


def _close(trades, outcome_exit, notional=1000, qty=10, price=100, recommendation="BUY"):
    opened = datetime(2026, 12, 1, 10, 0, tzinfo=ET)
    trade_id = trades.log_entry(
        ticker="AAPL", signal_date=opened, entry_date=opened, entry_price=price, qty=qty,
        notional=notional, recommendation=recommendation, composite_score=0.8, signal_breakdown={},
    )
    trades.log_exit(trade_id, opened, exit_price=outcome_exit)
    return trade_id


def test_loss_of_half_the_weeks_capital_pauses(tmp_path):
    gov, trades = _gov(tmp_path)
    _close(trades, outcome_exit=50)  # long, -50% of $1,000 = -$500

    paused = gov.evaluate_pause("composite_day", NOW)

    assert paused
    assert gov.is_paused("composite_day")
    allowed, reason = gov.gate("composite_day", 100, ACCOUNT, NOW)
    assert not allowed
    assert reason.startswith("strategy paused:")
    assert "-50%" in gov.get_state("composite_day")["paused_reason"]


def test_loss_just_inside_the_line_does_not_pause(tmp_path):
    gov, trades = _gov(tmp_path)
    _close(trades, outcome_exit=51)  # -49%

    assert gov.evaluate_pause("composite_day", NOW) is False
    assert gov.gate("composite_day", 100, ACCOUNT, NOW)[0] is True


def test_short_uses_qty_times_price(tmp_path):
    gov, trades = _gov(tmp_path)
    # notional is intentionally wrong. 10 shares * $100, price up to 150 is -50% on a short.
    _close(trades, outcome_exit=150, notional=1, qty=10, price=100, recommendation="SHORT")

    assert gov.evaluate_pause("composite_day", NOW)
    reason = gov.get_state("composite_day")["paused_reason"]
    assert "$1000.00 deployed" in reason
    assert "$-500.00" in reason


def test_enable_clears_the_pause(tmp_path):
    gov, trades = _gov(tmp_path)
    _close(trades, outcome_exit=50)
    gov.evaluate_pause("composite_day", NOW)
    gov.enable("composite_day", NOW)

    assert gov.is_paused("composite_day") is False
    names = {row["strategy"]: row for row in gov.list_strategies(NOW)}
    assert names["composite_day"]["paused"] is False
    assert names["prior_week_breakout"]["paused"] is False
    # The same week's old loss does not immediately re-pause the strategy.
    assert gov.gate("composite_day", 100, ACCOUNT, NOW)[0] is True
