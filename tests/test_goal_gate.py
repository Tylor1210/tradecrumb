"""Scorecard eligibility uses live paper trades only."""

from datetime import datetime
from zoneinfo import ZoneInfo

from signal_engine.paper_trading.governance import ELIGIBLE_MIN_TRADES, PaperGovernance
from signal_engine.paper_trading.tracker import TradeTracker
from signal_engine.weekend_swing.tracker import WeekendSwingTracker

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 5, 16, 30, tzinfo=ET)


def _gov(tmp_path):
    trades = TradeTracker(tmp_path / "paper.db")
    weekend = WeekendSwingTracker(tmp_path / "weekend.db")
    return PaperGovernance(trades, weekend, {}), trades


def _closed(trades, n, win_exit, loss_exit, wins, notional=1000, price=100):
    opened = datetime(2026, 6, 2, 10, 0, tzinfo=ET)
    for i in range(n):
        trade_id = trades.log_entry(
            ticker="AAPL", signal_date=opened, entry_date=opened, entry_price=price, qty=notional / price,
            notional=notional, recommendation="BUY", composite_score=0.8, signal_breakdown={},
            trade_id=f"t{i}",
        )
        exit_price = win_exit if i < wins else loss_exit
        trades.log_exit(trade_id, opened, exit_price=exit_price)


def _row(gov):
    return next(row for row in gov.build_scorecard(NOW)["strategies"] if row["strategy"] == "composite_day")


def test_eligible_only_when_win_rate_profit_and_sample_all_clear(tmp_path):
    gov, trades = _gov(tmp_path)
    # 14 wins at +20% ($200) and 6 losses at -10% ($-100): win rate 70%, P&L $2,200 on $20,000.
    _closed(trades, 20, win_exit=120, loss_exit=90, wins=14)

    row = _row(gov)
    assert row["closed_trades"] == 20
    assert row["win_rate_pct"] == 70.0
    assert row["pnl_dollars"] == 2200
    assert row["deployed"] == 20000
    assert row["eligible"] is True


def test_nineteen_trades_is_not_enough(tmp_path):
    gov, trades = _gov(tmp_path)
    _closed(trades, ELIGIBLE_MIN_TRADES - 1, win_exit=120, loss_exit=90, wins=19)
    assert _row(gov)["eligible"] is False


def test_win_rate_below_seventy_is_not_eligible(tmp_path):
    gov, trades = _gov(tmp_path)
    _closed(trades, 20, win_exit=120, loss_exit=90, wins=13)  # 65%
    assert _row(gov)["eligible"] is False


def test_profit_below_ten_percent_is_not_eligible(tmp_path):
    gov, trades = _gov(tmp_path)
    # 14 wins at +1% ($10) and 6 flat losses at -1% ($-10): win rate 70%, P&L $80 / $20,000 = 0.4%.
    _closed(trades, 20, win_exit=101, loss_exit=99, wins=14)
    row = _row(gov)
    assert row["win_rate_pct"] == 70.0
    assert row["eligible"] is False


def test_backtest_section_never_flips_eligibility(tmp_path):
    gov, trades = _gov(tmp_path)
    _closed(trades, 3, win_exit=110, loss_exit=90, wins=3)
    report = gov.build_scorecard(NOW, backtest=[{"strategy": "composite_day", "note": "simulated win rate 99%"}])
    text = gov.render_scorecard(report)

    live = next(row for row in report["strategies"] if row["strategy"] == "composite_day")
    assert live["eligible"] is False
    assert "LIVE PAPER ONLY" in text
    live_section, backtest_section = text.split("## Backtest (not used for eligibility)", 1)
    assert "never count" in backtest_section
    assert "simulated win rate 99%" in backtest_section
    live_line = next(line for line in live_section.splitlines() if line.startswith("| composite_day |"))
    assert live_line.endswith("| no |")

    path = gov.write_scorecard(NOW, out_dir=tmp_path / "reports", backtest=report["backtest"])
    assert path.name == "2026-12-05-scorecard.md"
    assert path.read_text() == text
