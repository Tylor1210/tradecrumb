"""Monthly paper budget: pace the remaining loss allowance across weekdays."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from signal_engine.paper_trading.governance import (
    PaperGovernance,
    pace_allows,
    remaining_trading_days,
)
from signal_engine.paper_trading.tracker import TradeTracker
from signal_engine.weekend_swing.tracker import WeekendSwingTracker

ET = ZoneInfo("America/New_York")
ACCOUNT = {"equity": 100_000.0, "buying_power": 100_000.0}


def _gov(tmp_path, budget=None):
    trades = TradeTracker(tmp_path / "paper.db")
    weekend = WeekendSwingTracker(tmp_path / "weekend.db")
    return PaperGovernance(trades, weekend, budget or {}), trades


def test_remaining_weekdays_include_today():
    assert remaining_trading_days(date(2026, 12, 4)) == 20  # Friday through Dec 31
    assert remaining_trading_days(date(2026, 3, 30)) == 2   # Monday and Tuesday
    assert remaining_trading_days(date(2026, 2, 27)) == 1   # Friday, then the weekend
    assert remaining_trading_days(date(2026, 1, 31)) == 0   # Saturday, month ends


def test_pace_rejects_a_trade_larger_than_the_daily_slice():
    allowed, reason = pace_allows(remaining_budget=1000, remaining_days=20, trade_notional=60)
    assert not allowed
    assert "pace:" in reason
    assert pace_allows(1000, 20, 40)[0]


def test_budget_skips_when_daily_allowance_is_below_trade_size(tmp_path, caplog):
    caplog.set_level("INFO", logger="signal_engine.paper_trading.governance")
    gov, _trades = _gov(tmp_path, {"monthly_risk_dollars": 1000, "max_open_notional": 20000})
    now = datetime(2026, 12, 4, 10, 0, tzinfo=ET)

    allowed, reason = gov.gate("composite_day", 60, ACCOUNT, now)

    assert not allowed
    assert reason.startswith("pace:")
    assert "skip_reason=" in caplog.text


def test_realized_loss_shrinks_the_remaining_budget(tmp_path):
    gov, trades = _gov(tmp_path, {"monthly_risk_dollars": 1000, "max_open_notional": 20000})
    now = datetime(2026, 12, 4, 10, 0, tzinfo=ET)
    trade_id = trades.log_entry(
        ticker="AAPL", signal_date=now, entry_date=now, entry_price=100, qty=10, notional=1000,
        recommendation="BUY", composite_score=0.8, signal_breakdown={},
    )
    trades.log_exit(trade_id, now, exit_price=60)  # -40% -> -$400, under the weekly pause line

    # 600 left / 20 days = $30. A $40 trade is too big; a $10 trade fits.
    assert gov.gate("composite_day", 40, ACCOUNT, now)[0] is False
    assert gov.gate("composite_day", 10, ACCOUNT, now)[0] is True


def test_default_budget_is_ten_percent_of_starting_month_equity(tmp_path):
    gov, _trades = _gov(tmp_path, {})
    now = datetime(2026, 12, 4, 10, 0, tzinfo=ET)
    account = {"equity": 50_000.0, "buying_power": 50_000.0}

    # 10% of 50,000 is 5,000; / 20 days = 250, which is under a 1,000 trade.
    assert gov.gate("composite_day", 1000, account, now)[0] is False
    assert gov.gate("composite_day", 200, account, now)[0] is True

    # Later in the month the recorded starting equity stays 50,000.
    smaller = {"equity": 1_000.0, "buying_power": 1_000.0}
    assert gov.gate("composite_day", 100, smaller, now)[0] is True


def test_open_notional_cap_counts_both_lanes(tmp_path):
    gov, trades = _gov(tmp_path, {"monthly_risk_dollars": 100_000, "max_open_notional": 20000})
    now = datetime(2026, 12, 4, 10, 0, tzinfo=ET)
    trades.log_entry(
        ticker="AAPL", signal_date=now, entry_date=now, entry_price=100, qty=150, notional=15000,
        recommendation="BUY", composite_score=0.8, signal_breakdown={},
    )
    from types import SimpleNamespace
    signal = SimpleNamespace(
        ticker="MSFT", strategy="prior_week_breakout", direction="long", entry_price=100.0,
        stop_price=90.0, date=now, breakdown={},
    )
    sid = gov.weekend.log_triggered_signal(signal, "2026-11-30")
    gov.weekend.submit_signal(sid, qty=40, notional=4000, broker_trade_id="b", entry_price=100)

    assert gov.open_notional() == 19000
    blocked, reason = gov.gate("composite_day", 2000, ACCOUNT, now)
    assert not blocked and "max open notional" in reason
    assert gov.gate("composite_day", 500, ACCOUNT, now)[0] is True


def test_buying_power_and_equity_block_a_new_entry(tmp_path):
    gov, _trades = _gov(tmp_path, {"monthly_risk_dollars": 100_000})
    now = datetime(2026, 12, 4, 10, 0, tzinfo=ET)
    assert gov.gate("composite_day", 1000, {"equity": 50_000, "buying_power": 400}, now)[0] is False
    assert gov.gate("composite_day", 1000, {"equity": 400, "buying_power": 50_000}, now)[0] is False
    assert gov.gate("composite_day", 1000, None, now)[0] is False


def test_no_trading_days_left_skips(tmp_path):
    gov, _trades = _gov(tmp_path, {"monthly_risk_dollars": 1000})
    now = datetime(2026, 1, 31, 11, 0, tzinfo=ET)
    allowed, reason = gov.gate("composite_day", 10, ACCOUNT, now)
    assert not allowed
    assert "no trading days" in reason
