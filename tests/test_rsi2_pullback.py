"""RSI(2) pullback rules, the daily backtest, and the close-window live gate."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml

from signal_engine.paper_trading.governance import KNOWN_STRATEGIES, STRATEGY_RSI2
from signal_engine.paper_trading.live_trigger import LiveDayTradeTrigger
from signal_engine.paper_trading.orders import rsi2_entry_id, rsi2_exit_id
from signal_engine.strategies import rsi2_pullback as rsi2

ET = ZoneInfo("America/New_York")
WHEN = datetime(2026, 12, 7, 15, 50, tzinfo=ET)
CFG = rsi2.load_cfg({
    rsi2.STRATEGY: {
        "enabled": True,
        "trade_size": 1000.0,
        "symbols": ["SPY", "QQQ"],
        "rsi_period": 2,
        "rsi_entry_below": 10,
        "trend_sma": 200,
        "exit_sma": 5,
        "max_hold_trading_days": 5,
        "stop_pct": 5.0,
    }
})


def _daily(closes, start="2024-01-02"):
    idx = pd.bdate_range(start, periods=len(closes), tz=ET)
    close = [float(value) for value in closes]
    return pd.DataFrame({
        "open": close,
        "high": [value + 1 for value in close],
        "low": [value - 1 for value in close],
        "close": close,
        "volume": 1_000_000,
    }, index=idx)


def _climb(n=230, start=100.0, step=0.4):
    return [start + i * step for i in range(n)]


def test_yaml_enables_spy_and_qqq_at_one_thousand_dollars():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "paper_trading.yaml").read_text())
    section = cfg["rsi2_pullback"]
    assert section["enabled"] is True
    assert section["trade_size"] == 1000.0
    assert section["symbols"] == ["SPY", "QQQ"]
    assert section["entry_window_start_et"] == "15:45"
    assert section["entry_window_end_et"] == "15:55"
    assert STRATEGY_RSI2 in KNOWN_STRATEGIES


def test_close_window_is_1545_through_1555():
    assert rsi2.in_entry_window(WHEN.replace(hour=15, minute=44), CFG) is False
    assert rsi2.in_entry_window(WHEN.replace(minute=45), CFG) is True
    assert rsi2.in_entry_window(WHEN, CFG) is True
    assert rsi2.in_entry_window(WHEN.replace(minute=55), CFG) is True
    assert rsi2.in_entry_window(WHEN.replace(minute=56), CFG) is False
    assert rsi2.in_entry_window(WHEN.replace(hour=10, minute=30), CFG) is False


def test_two_down_days_drive_rsi2_under_10():
    closes = _climb() + [180, 160]
    value = rsi2.rsi(pd.Series(closes, dtype=float), 2).iloc[-1]
    assert value < 10


def test_buys_only_when_rsi2_is_under_10_and_close_is_above_sma200():
    up = _climb(230, 100, 0.5)
    trades = rsi2.simulate(_daily(up + [200, 198, 199, 202, 208, 220]), CFG)
    assert len(trades) == 1
    assert trades[0]["entry"] == pytest.approx(200)
    assert trades[0]["exit"] == pytest.approx(208)
    assert trades[0]["reason"] == "sma"
    assert trades[0]["pnl"] == pytest.approx(40)

    # The whole history sits under a flat 200-day average, so the dip is not a buy.
    assert rsi2.simulate(_daily([100.0] * 220 + [90, 80]), CFG) == []

    # A one-point dip does not push RSI(2) under 10.
    assert rsi2.simulate(_daily(up + [214, 213]), CFG) == []


def test_exits_after_five_trading_days_when_the_close_stays_under_sma5():
    closes = _climb(230, 100, 0.5) + [200, 198, 197.5, 197, 196.5, 196]
    trades = rsi2.simulate(_daily(closes), CFG)
    assert len(trades) == 1
    assert trades[0]["reason"] == "time"
    assert trades[0]["entry"] == pytest.approx(200)
    assert trades[0]["exit"] == pytest.approx(196)
    held = pd.bdate_range(trades[0]["entry_time"], trades[0]["exit_time"], tz=ET)
    assert len(held) - 1 == 5


def test_five_percent_stop_and_a_gap_through_it():
    up = _climb(230, 100, 0.5)
    frame = _daily(up + [200, 200])
    frame.iloc[-1, frame.columns.get_loc("open")] = 180
    frame.iloc[-1, frame.columns.get_loc("low")] = 178
    frame.iloc[-1, frame.columns.get_loc("close")] = 182
    trades = rsi2.simulate(frame, CFG)
    assert trades[0]["reason"] == "stop"
    assert trades[0]["entry"] == pytest.approx(200)
    assert trades[0]["exit"] == pytest.approx(180)
    assert trades[0]["pnl"] == pytest.approx(round(1000 * (180 - 200) / 200, 2))

    touched = _daily(up + [200, 200])
    touched.iloc[-1, touched.columns.get_loc("open")] = 198
    touched.iloc[-1, touched.columns.get_loc("high")] = 199
    touched.iloc[-1, touched.columns.get_loc("low")] = 185
    touched.iloc[-1, touched.columns.get_loc("close")] = 196
    stopped = rsi2.simulate(touched, CFG)
    assert stopped[0]["reason"] == "stop"
    assert stopped[0]["exit"] == pytest.approx(200 * 0.95)


def test_backtest_sums_closed_trades_and_ignores_an_open_mark():
    closes = _climb(230, 100, 0.5) + [200, 198, 199, 202, 208, 220]
    summary = rsi2.run_backtest({"SPY": _daily(closes), "QQQ": _daily(closes)}, CFG)
    assert summary["trade_count"] == summary["by_symbol"]["SPY"]["trade_count"] * 2
    assert summary["pnl_dollars"] == pytest.approx(
        summary["by_symbol"]["SPY"]["pnl_dollars"] + summary["by_symbol"]["QQQ"]["pnl_dollars"]
    )
    assert summary["first_entry"] is not None


def _trigger(enabled=True):
    trigger = LiveDayTradeTrigger.__new__(LiveDayTradeTrigger)
    trigger.pt_config = {"rsi2_pullback": {"enabled": enabled, "trade_size": 1000.0, "symbols": ["SPY", "QQQ"]}}
    trigger.sig_config = {}
    trigger.wl_config = {"tickers": [{"symbol": "AAPL", "public": True}]}
    trigger.trade_size = 1000.0
    trigger.execution_threshold = 0.55
    trigger.max_positions = 10
    trigger.tracker = MagicMock()
    trigger.broker = MagicMock()
    trigger.tracker.get_open_trades.return_value = []
    trigger.tracker.get_by_client_order_id.return_value = None
    trigger.tracker.log_entry.return_value = "trade-rsi2-1"
    trigger.governance = MagicMock()
    trigger.governance.gate.return_value = (True, "")
    trigger._account_snapshot = lambda: {"equity": 100000.0, "buying_power": 50000.0}
    return trigger


def test_live_entry_is_long_only_in_the_close_window(monkeypatch):
    trigger = _trigger()
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1.0]})})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 400.0})
    monkeypatch.setattr(
        rsi2, "_signal_row",
        lambda df, price, now, cfg: pd.Series({"rsi": 4.0, "sma_trend": 300.0, "close": 400.0, "sma_exit": 390.0}),
    )
    trigger.broker.submit_market_buy.return_value = {
        "id": "order-rsi2-1", "filled_avg_price": 400.0, "qty": 2.5, "status": "filled", "newly_sent": True,
    }

    entered = rsi2.maybe_enter(trigger, WHEN)

    assert [row["ticker"] for row in entered] == ["SPY"]
    assert entered[0]["side"] == "BUY"
    trigger.broker.submit_market_buy.assert_called_once_with(
        "SPY", notional=1000.0, client_order_id=rsi2_entry_id("20261207", "SPY"),
    )
    trigger.broker.submit_market_short.assert_not_called()
    logged = trigger.tracker.log_entry.call_args.kwargs
    assert logged["strategy"] == "rsi2_pullback"
    assert logged["hold_period"] == "swing"
    assert logged["recommendation"] == "BUY"
    trigger.governance.gate.assert_called_once()
    assert trigger.governance.gate.call_args.args[0] == "rsi2_pullback"
    assert trigger.governance.gate.call_args.args[1] == 1000.0


def test_disabled_flag_and_the_morning_clock_block_entries(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("bars should not be fetched")

    monkeypatch.setattr(rsi2, "fetch_daily", explode)
    assert rsi2.maybe_enter(_trigger(enabled=False), WHEN) == []
    assert rsi2.maybe_enter(_trigger(), WHEN.replace(hour=10, minute=30)) == []


def test_entry_day_morning_low_does_not_stop_the_trade_out(monkeypatch):
    trigger = _trigger()
    trade = {
        "trade_id": "rsi-1",
        "ticker": "SPY",
        "strategy": "rsi2_pullback",
        "recommendation": "BUY",
        "hold_period": "swing",
        "qty": 2,
        "entry_price": 100.0,
        "entry_date": WHEN.isoformat(),
    }
    trigger.tracker.get_open_trades.return_value = [trade]
    idx = pd.DatetimeIndex([pd.Timestamp(WHEN.date(), tz=ET)])
    daily = pd.DataFrame({"open": [100.0], "high": [101.0], "low": [80.0], "close": [98.0], "volume": [1]}, index=idx)
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"SPY": daily})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 98.0})

    assert rsi2.manage_open_positions(trigger, WHEN) == []
    trigger.broker.close_opened_qty.assert_not_called()


def test_stop_closes_only_the_lane_quantity(monkeypatch):
    trigger = _trigger()
    opened = WHEN - pd.Timedelta(days=3)
    trade = {
        "trade_id": "rsi-2",
        "ticker": "QQQ",
        "strategy": "rsi2_pullback",
        "recommendation": "BUY",
        "hold_period": "swing",
        "qty": 4,
        "entry_price": 100.0,
        "entry_date": opened.isoformat(),
    }
    trigger.tracker.get_open_trades.return_value = [trade]
    trigger.tracker.log_exit.return_value = -6.0
    trigger.broker.get_order.return_value = None
    trigger.broker.get_order_by_client_id.return_value = None
    trigger.broker.close_opened_qty.return_value = {"filled_avg_price": 94.0, "qty": 4, "status": "filled"}
    idx = pd.bdate_range("2026-12-04", periods=2, tz=ET)
    daily = pd.DataFrame({
        "open": [100.0, 97.0],
        "high": [101.0, 98.0],
        "low": [99.0, 93.0],
        "close": [100.0, 96.0],
        "volume": [1, 1],
    }, index=idx)
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"QQQ": daily})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"QQQ": 96.0})

    closed = rsi2.manage_open_positions(trigger, WHEN)

    assert closed[0]["ticker"] == "QQQ"
    assert trigger.broker.close_opened_qty.call_args.args[:3] == ("QQQ", 4.0, "long")
    assert trigger.broker.close_opened_qty.call_args.kwargs["client_order_id"] == rsi2_exit_id("rsi-2")
    trigger.broker.close_position.assert_not_called()
    trigger.governance.evaluate_pause.assert_called_once()
    assert trigger.governance.evaluate_pause.call_args.args[0] == "rsi2_pullback"


def test_day_trade_flatten_leaves_the_multi_day_hold_open():
    trigger = _trigger()
    trigger.tracker.get_open_trades.return_value = [
        {
            "hold_period": "swing", "strategy": "rsi2_pullback", "ticker": "SPY",
            "qty": 2, "recommendation": "BUY", "entry_price": 500.0, "trade_id": "rsi-open",
        },
        {
            "hold_period": "intraday", "strategy": "composite_day", "ticker": "AAPL",
            "qty": 1, "recommendation": "BUY", "entry_price": 100.0, "trade_id": "day-1",
        },
    ]
    trigger.broker.get_order.return_value = None
    trigger.broker.get_order_by_client_id.return_value = None
    trigger.broker.close_opened_qty.return_value = {"filled_avg_price": 101.0, "qty": 1, "status": "filled"}

    closed = trigger.exit_intraday_positions(WHEN)

    assert [row["ticker"] for row in closed] == ["AAPL"]
    trigger.governance.evaluate_pause.assert_called_once_with("composite_day", WHEN)


def test_opposite_side_lot_blocks_the_rsi2_entry(monkeypatch):
    trigger = _trigger()
    trigger.tracker.get_open_trades.return_value = [
        {"ticker": "SPY", "strategy": "composite_day", "recommendation": "SHORT"},
    ]
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1.0]})})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 400.0})
    monkeypatch.setattr(
        rsi2, "_signal_row",
        lambda df, price, now, cfg: pd.Series({"rsi": 4.0, "sma_trend": 300.0, "close": 400.0, "sma_exit": 390.0}),
    )

    assert rsi2.maybe_enter(trigger, WHEN) == []
    trigger.broker.submit_market_buy.assert_not_called()


def test_partial_entry_stays_pending_until_every_share_fills(monkeypatch):
    trigger = _trigger()
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1.0]})})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 400.0})
    monkeypatch.setattr(
        rsi2, "_signal_row",
        lambda df, price, now, cfg: pd.Series({"rsi": 4.0, "sma_trend": 300.0, "close": 400.0, "sma_exit": 390.0}),
    )
    trigger.broker.submit_market_buy.return_value = {
        "id": "order-rsi2-p", "filled_avg_price": 400.0, "filled_qty": 1.0, "qty": 1.0,
        "status": "partially_filled", "newly_sent": True,
    }

    entered = rsi2.maybe_enter(trigger, WHEN)

    assert entered == []
    logged = trigger.tracker.log_entry.call_args.kwargs
    assert logged["entry_price"] is None
    assert logged["strategy"] == "rsi2_pullback"


def test_exit_closes_every_share_after_a_partial_fill(monkeypatch):
    trigger = _trigger()
    opened = WHEN - pd.Timedelta(days=3)
    trade = {
        "trade_id": "rsi-partial",
        "ticker": "QQQ",
        "strategy": "rsi2_pullback",
        "recommendation": "BUY",
        "hold_period": "swing",
        "qty": 2,
        "entry_price": 100.0,
        "entry_date": opened.isoformat(),
    }
    trigger.tracker.get_open_trades.return_value = [trade]
    trigger.tracker.log_exit.return_value = -6.0
    trigger.broker.get_order.return_value = {
        "status": "filled", "filled_qty": 4.0, "filled_avg_price": 100.0,
    }
    trigger.broker.get_order_by_client_id.return_value = None
    trigger.broker.close_opened_qty.side_effect = [
        {"filled_avg_price": 94.0, "filled_qty": 1.5, "qty": 1.5, "status": "canceled"},
        {"filled_avg_price": 94.0, "filled_qty": 2.5, "qty": 2.5, "status": "filled"},
    ]
    idx = pd.bdate_range("2026-12-04", periods=2, tz=ET)
    daily = pd.DataFrame({
        "open": [100.0, 97.0],
        "high": [101.0, 98.0],
        "low": [99.0, 93.0],
        "close": [100.0, 96.0],
        "volume": [1, 1],
    }, index=idx)
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"QQQ": daily})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"QQQ": 96.0})

    closed = rsi2.manage_open_positions(trigger, WHEN)

    assert closed[0]["ticker"] == "QQQ"
    trigger.tracker.update_fill.assert_called_once_with("rsi-partial", 100.0, 4.0, 400.0)
    assert [call.args[1] for call in trigger.broker.close_opened_qty.call_args_list] == [4.0, 2.5]
    trigger.tracker.log_exit.assert_called_once()


def test_close_run_checks_rsi2_before_day_trade_retries(monkeypatch):
    from signal_engine.paper_trading import live_trigger

    trigger = _trigger()
    order = []
    trigger._refresh_pending_entries = lambda: None
    trigger.enter_new_trades = lambda now: order.append("day-enter") or []
    trigger.exit_intraday_positions = lambda now: order.append("flatten") or []
    monkeypatch.setattr(rsi2, "manage_open_positions", lambda trigger, now: order.append("rsi2-manage") or [])
    monkeypatch.setattr(rsi2, "maybe_enter", lambda trigger, now: order.append(("rsi2-enter", now.hour, now.minute)) or [])
    monkeypatch.setattr(live_trigger, "datetime", type("D", (), {
        "now": staticmethod(lambda tz=None: WHEN),
    }))

    trigger.run_once()

    assert order == ["rsi2-manage", ("rsi2-enter", 15, 50), "flatten"]


def test_pending_entry_uses_a_position_slot(monkeypatch):
    trigger = _trigger()
    trigger.max_positions = 1
    monkeypatch.setattr(
        rsi2, "fetch_daily",
        lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1.0]}), "QQQ": pd.DataFrame({"close": [1.0]})},
    )
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 400.0, "QQQ": 300.0})
    monkeypatch.setattr(
        rsi2, "_signal_row",
        lambda df, price, now, cfg: pd.Series({"rsi": 4.0, "sma_trend": 300.0, "close": 400.0, "sma_exit": 390.0}),
    )
    trigger.broker.submit_market_buy.return_value = {
        "id": "order-rsi2-p", "filled_avg_price": 400.0, "filled_qty": 1.0, "qty": 1.0,
        "status": "partially_filled", "newly_sent": True,
    }

    assert rsi2.maybe_enter(trigger, WHEN) == []
    trigger.broker.submit_market_buy.assert_called_once()
    assert trigger.broker.submit_market_buy.call_args.args[0] == "SPY"


def test_unfinished_exit_is_resumed_the_next_morning(monkeypatch):
    trigger = _trigger()
    opened = WHEN - pd.Timedelta(days=3)
    trade = {
        "trade_id": "rsi-resume",
        "ticker": "SPY",
        "strategy": "rsi2_pullback",
        "recommendation": "BUY",
        "hold_period": "swing",
        "qty": 2,
        "entry_price": 100.0,
        "entry_date": opened.isoformat(),
    }
    trigger.tracker.get_open_trades.return_value = [trade]
    trigger.tracker.log_exit.return_value = 1.0
    trigger.broker.get_order.return_value = {
        "status": "filled", "filled_qty": 2.0, "filled_avg_price": 100.0,
    }
    filled_exit = {"status": "filled", "filled_qty": 2.0, "qty": 2.0, "filled_avg_price": 101.0}

    def lookup(cid):
        if cid == rsi2_exit_id("rsi-resume"):
            return filled_exit
        return None

    trigger.broker.get_order_by_client_id.side_effect = lookup
    idx = pd.bdate_range("2026-12-04", periods=2, tz=ET)
    daily = pd.DataFrame({
        "open": [100.0, 101.0],
        "high": [101.0, 102.0],
        "low": [99.0, 100.0],
        "close": [100.0, 101.0],
        "volume": [1, 1],
    }, index=idx)
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"SPY": daily})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 101.0})

    closed = rsi2.manage_open_positions(trigger, WHEN.replace(hour=10, minute=30))

    assert closed[0]["ticker"] == "SPY"
    trigger.broker.close_opened_qty.assert_not_called()
    trigger.tracker.log_exit.assert_called_once()
    assert trigger.tracker.log_exit.call_args.kwargs["notes"] == "auto-exit: resume"


def test_unreadable_weekly_book_blocks_rsi2_entry(monkeypatch):
    from signal_engine.paper_trading.lanes import LaneBookError

    trigger = _trigger()
    monkeypatch.setattr(rsi2, "fetch_daily", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1.0]})})
    monkeypatch.setattr(rsi2, "fetch_marks", lambda *args, **kwargs: {"SPY": 400.0})
    monkeypatch.setattr(
        rsi2, "_signal_row",
        lambda df, price, now, cfg: pd.Series({"rsi": 4.0, "sma_trend": 300.0, "close": 400.0, "sma_exit": 390.0}),
    )
    monkeypatch.setattr(rsi2, "weekend_submitted", lambda: (_ for _ in ()).throw(LaneBookError("unreadable")))

    assert rsi2.maybe_enter(trigger, WHEN) == []
    trigger.broker.submit_market_buy.assert_not_called()
