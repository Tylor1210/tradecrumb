"""VWAP / EMA pullback rules, the event backtest, and the live-loop wiring."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml

from signal_engine.paper_trading.governance import KNOWN_STRATEGIES, STRATEGY_VWAP_EMA
from signal_engine.paper_trading.live_trigger import LiveDayTradeTrigger
from signal_engine.paper_trading.orders import vwap_entry_id, vwap_exit_id
from signal_engine.strategies import vwap_ema_pullback as vwap

ET = ZoneInfo("America/New_York")
WHEN = datetime(2026, 12, 7, 10, 30, tzinfo=ET)
CFG = vwap.load_cfg({
    vwap.STRATEGY: {
        "enabled": True,
        "trade_size": 1000.0,
        "pullback_tolerance_pct": 0.1,
        "target_r": 2.0,
        "stop_buffer_pct": 0.05,
        "entry_after_et": "09:45",
        "entry_before_et": "15:00",
        "flatten_et": "15:45",
    }
})


def _bar(ts, open_, high, low, close, ema9, ema20, vwap_value, volume=1000):
    return {
        "ts": pd.Timestamp(ts, tz=ET),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "ema9": ema9,
        "ema20": ema20,
        "vwap": vwap_value,
        "volume": volume,
    }


def _frame(rows):
    df = pd.DataFrame(rows).set_index("ts")
    return df


def _long_entry_row(ts="2026-12-07 10:00"):
    # Low tags EMA9, close is back above it, and the trend is up.
    return _bar(ts, 100.0, 100.2, 99.5, 100.0, 99.6, 98.0, 99.4)


def test_yaml_enables_the_strategy_at_one_thousand_dollars():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "paper_trading.yaml").read_text())
    section = cfg["vwap_ema_pullback"]
    assert section["enabled"] is True
    assert section["trade_size"] == 1000.0
    assert section["entry_after_et"] == "09:45"
    assert section["entry_before_et"] == "15:00"
    assert section["flatten_et"] == "15:45"
    assert STRATEGY_VWAP_EMA in KNOWN_STRATEGIES


def test_universe_is_spy_qqq_and_public_watchlist_names():
    symbols = vwap.universe({
        "tickers": [
            {"symbol": "AAPL", "public": True},
            {"symbol": "SPY", "public": True},
            {"symbol": "SPACEX", "public": False},
        ]
    })
    assert symbols[:2] == ["SPY", "QQQ"]
    assert "AAPL" in symbols
    assert symbols.count("SPY") == 1
    assert "SPACEX" not in symbols


def test_session_vwap_resets_each_day_and_ignores_the_vendor_column():
    idx = pd.to_datetime([
        "2026-12-07 09:25",
        "2026-12-07 09:30",
        "2026-12-07 09:35",
        "2026-12-08 09:30",
    ]).tz_localize(ET)
    df = pd.DataFrame({
        "open": [1, 10, 20, 30],
        "high": [1, 10, 20, 30],
        "low": [1, 10, 20, 30],
        "close": [1, 10, 20, 30],
        "volume": [1000, 100, 100, 50],
        "vwap": [999, 999, 999, 999],
    }, index=idx)
    prepared = vwap.prepare(df)
    assert list(prepared.index.strftime("%H:%M")) == ["09:30", "09:35", "09:30"]
    assert prepared["vwap"].iloc[0] == pytest.approx(10)
    assert prepared["vwap"].iloc[1] == pytest.approx(15)
    assert prepared["vwap"].iloc[2] == pytest.approx(30)
    assert (prepared["vwap"] != 999).all()


def test_ema_matches_the_standard_span_formula():
    close = pd.Series([1, 2, 3, 4, 5], dtype=float)
    assert vwap.ema(close, 9).iloc[1] == pytest.approx(1.2)


def test_long_entry_stop_is_just_below_the_lower_of_pullback_and_vwap_and_target_is_2r():
    trades = vwap.simulate(_frame([
        _long_entry_row(),
        _bar("2026-12-07 10:05", 100.2, 102.0, 100.0, 101.5, 99.7, 98.1, 99.5),
    ]), CFG)
    assert len(trades) == 1
    trade = trades[0]
    assert trade["side"] == "long"
    assert trade["reason"] == "target"
    stop = min(99.5, 99.4) * (1 - 0.05 / 100)
    assert trade["entry"] == pytest.approx(100)
    risk = 100 - stop
    assert trade["exit"] == pytest.approx(100 + 2 * risk)
    assert trade["pnl"] == pytest.approx(round(1000 * (trade["exit"] - 100) / 100, 2))


def test_stop_wins_when_the_same_bar_also_reaches_the_target():
    trades = vwap.simulate(_frame([
        _long_entry_row(),
        _bar("2026-12-07 10:05", 100.0, 103.0, 99.0, 101.0, 99.7, 98.1, 99.5),
    ]), CFG)
    assert trades[0]["reason"] == "stop"
    assert trades[0]["pnl"] < 0


def test_a_gap_through_the_stop_fills_at_the_open():
    trades = vwap.simulate(_frame([
        _long_entry_row(),
        _bar("2026-12-07 10:05", 98.0, 98.5, 97.5, 98.2, 99.7, 98.1, 99.5),
    ]), CFG)
    assert trades[0]["reason"] == "stop"
    assert trades[0]["exit"] == pytest.approx(98.0)


def test_no_entry_before_0945_or_after_1500_and_flatten_at_1545():
    early = vwap.simulate(_frame([_long_entry_row("2026-12-07 09:40")]), CFG)
    assert early == []

    late = vwap.simulate(_frame([_long_entry_row("2026-12-07 15:05")]), CFG)
    assert late == []

    hold = [_long_entry_row("2026-12-07 10:00")]
    hold.append(_bar("2026-12-07 10:05", 100.1, 100.4, 99.8, 100.2, 99.7, 98.1, 99.5))
    hold.append(_bar("2026-12-07 15:40", 100.1, 100.4, 99.8, 100.2, 99.8, 98.2, 99.6))
    hold.append(_bar("2026-12-07 15:45", 100.1, 100.4, 99.8, 100.3, 99.8, 98.2, 99.6))
    trades = vwap.simulate(_frame(hold), CFG)
    assert len(trades) == 1
    assert trades[0]["reason"] == "flatten"
    assert trades[0]["exit"] == pytest.approx(100.3)
    assert pd.Timestamp(trades[0]["exit_time"]).strftime("%H:%M") == "15:45"


def test_setup_can_arm_before_the_window_and_enter_at_0945():
    trades = vwap.simulate(_frame([
        _long_entry_row("2026-12-07 09:40"),
        _bar("2026-12-07 09:45", 100.1, 100.4, 99.9, 100.2, 99.7, 98.1, 99.5),
        _bar("2026-12-07 09:50", 100.2, 102.5, 100.1, 102.0, 99.8, 98.1, 99.6),
    ]), CFG)
    assert len(trades) == 1
    assert pd.Timestamp(trades[0]["entry_time"]).strftime("%H:%M") == "09:45"


def test_a_pullback_does_not_carry_into_the_next_session():
    # 15:50 can arm, but the next morning is a new session. That bar is not
    # itself a touch, so a carried pullback would be the only way in.
    armed = _long_entry_row("2026-12-07 15:50")
    later = _bar("2026-12-08 09:45", 110.0, 110.5, 109.8, 110.2, 100.0, 90.0, 95.0)
    assert vwap.simulate(_frame([armed, later]), CFG) == []


def test_an_open_trade_flattens_when_the_session_ends_without_a_1545_bar():
    trades = vwap.simulate(_frame([
        _long_entry_row("2026-12-07 10:00"),
        _bar("2026-12-07 10:05", 100.1, 100.4, 99.8, 100.2, 99.7, 98.1, 99.5),
        _bar("2026-12-08 09:30", 100.2, 100.4, 100.0, 100.3, 99.8, 98.2, 99.6),
    ]), CFG)
    assert len(trades) == 1
    assert trades[0]["reason"] == "flatten"
    assert trades[0]["exit"] == pytest.approx(100.2)
    assert pd.Timestamp(trades[0]["exit_time"]).strftime("%Y-%m-%d %H:%M") == "2026-12-07 10:05"


def test_a_close_below_vwap_does_not_arm_a_long():
    row = _bar("2026-12-07 10:00", 99.2, 99.4, 98.5, 98.8, 99.0, 97.0, 99.5)
    assert vwap.simulate(_frame([row]), CFG) == []


def test_pullback_that_is_not_within_tolerance_does_not_arm():
    # The low stays well above EMA9, EMA20, and VWAP, so it never tags a level.
    row = _bar("2026-12-07 10:00", 110, 110.2, 109.9, 110.0, 100.0, 90.0, 95.0)
    assert vwap.simulate(_frame([row]), CFG) == []


def test_short_is_the_mirror_and_uses_whole_shares():
    # High tags VWAP from below, close is back under EMA9, trend is down.
    entry = _bar("2026-12-07 10:00", 100.4, 100.8, 100.1, 100.2, 100.6, 102.0, 101.0)
    target_bar = _bar("2026-12-07 10:05", 100.0, 100.1, 97.0, 98.0, 100.4, 102.0, 100.8)
    trades = vwap.simulate(_frame([entry, target_bar]), CFG)
    assert len(trades) == 1
    assert trades[0]["side"] == "short"
    assert trades[0]["reason"] == "target"
    assert trades[0]["pnl"] > 0
    stop = max(100.8, 101.0) * (1 + 0.05 / 100)
    risk = stop - 100.2
    assert trades[0]["exit"] == pytest.approx(100.2 - 2 * risk)
    qty = int(1000 // 100.2)
    assert trades[0]["pnl"] == pytest.approx(round(qty * (100.2 - trades[0]["exit"]), 2))


def test_backtest_window_drops_sessions_before_the_last_n(monkeypatch):
    rows = []
    for day, hour in (("2026-12-01", "10:00"), ("2026-12-02", "10:00"), ("2026-12-03", "10:00")):
        rows.append(_long_entry_row(f"{day} {hour}"))
        rows.append(_bar(f"{day} 10:05", 100.2, 102.0, 100.0, 101.5, 99.7, 98.1, 99.5))
    monkeypatch.setattr(vwap, "prepare", lambda df: df)
    summary = vwap.run_backtest({"SPY": _frame(rows)}, CFG, sessions=1)
    assert summary["trade_count"] == 1
    assert summary["sessions"] == 1
    assert summary["by_symbol"]["SPY"]["trade_count"] == 1
    assert summary["pnl_dollars"] == summary["by_symbol"]["SPY"]["pnl_dollars"]


def _trigger(enabled=True):
    trigger = LiveDayTradeTrigger.__new__(LiveDayTradeTrigger)
    trigger.pt_config = {"vwap_ema_pullback": {"enabled": enabled, "trade_size": 1000.0}}
    trigger.sig_config = {}
    trigger.wl_config = {"tickers": [{"symbol": "AAPL", "public": True}]}
    trigger.trade_size = 1000.0
    trigger.execution_threshold = 0.55
    trigger.max_positions = 10
    trigger.tracker = MagicMock()
    trigger.broker = MagicMock()
    trigger.tracker.get_open_trades.return_value = []
    trigger.tracker.get_by_client_order_id.return_value = None
    trigger.tracker.log_entry.return_value = "trade-vwap-1"
    trigger.governance = MagicMock()
    trigger.governance.gate.return_value = (True, "")
    trigger._account_snapshot = lambda: {"equity": 100000.0, "buying_power": 50000.0}
    return trigger


def _signal(side="long"):
    return {
        "side": side,
        "time": pd.Timestamp("2026-12-07 10:25", tz=ET),
        "entry": 50.0,
        "stop": 49.0,
        "target": 52.0,
        "pullback": 49.4,
        "vwap": 49.5,
        "ema9": 49.6,
        "ema20": 49.0,
    }


def test_live_entry_tags_the_strategy_and_asks_the_budget_gate(monkeypatch):
    trigger = _trigger()
    monkeypatch.setattr(vwap, "fetch_bars", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1]})})
    monkeypatch.setattr(vwap, "signals_for", lambda df, cfg, now: _signal("long"))
    trigger.broker.submit_market_buy.return_value = {
        "id": "order-vwap-1", "filled_avg_price": 50.0, "qty": 20, "status": "filled", "newly_sent": True,
    }

    entered = vwap.maybe_enter(trigger, WHEN)

    assert [row["ticker"] for row in entered] == ["SPY"]
    assert entered[0]["side"] == "BUY"
    trigger.broker.submit_market_buy.assert_called_once_with(
        "SPY", notional=1000.0, client_order_id=vwap_entry_id("20261207", "SPY", "BUY", "1025"),
    )
    logged = trigger.tracker.log_entry.call_args.kwargs
    assert logged["strategy"] == "vwap_ema_pullback"
    assert logged["hold_period"] == "intraday"
    assert logged["signal_breakdown"]["stop"] == 49.0
    assert logged["signal_breakdown"]["target"] == 52.0
    trigger.governance.gate.assert_called_once()
    assert trigger.governance.gate.call_args.args[0] == "vwap_ema_pullback"
    assert trigger.governance.gate.call_args.args[1] == 1000.0


def test_live_short_is_whole_shares_and_a_denied_gate_sends_nothing(monkeypatch):
    trigger = _trigger()
    monkeypatch.setattr(vwap, "fetch_bars", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1]})})
    monkeypatch.setattr(vwap, "signals_for", lambda df, cfg, now: _signal("short"))
    trigger.broker.submit_market_short.return_value = {
        "id": "order-vwap-s", "filled_avg_price": 50.0, "qty": 20, "status": "filled", "newly_sent": True,
    }
    entered = vwap.maybe_enter(trigger, WHEN)
    assert entered[0]["side"] == "SHORT"
    trigger.broker.submit_market_short.assert_called_once_with(
        "SPY", qty=20, client_order_id=vwap_entry_id("20261207", "SPY", "SHORT", "1025"),
    )

    trigger.governance.gate.return_value = (False, "strategy paused: test")
    trigger.broker.submit_market_short.reset_mock()
    assert vwap.maybe_enter(trigger, WHEN) == []
    trigger.broker.submit_market_short.assert_not_called()


def test_disabled_flag_and_the_clock_block_new_entries(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("bars should not be fetched")

    monkeypatch.setattr(vwap, "fetch_bars", explode)
    assert vwap.maybe_enter(_trigger(enabled=False), WHEN) == []
    assert vwap.maybe_enter(_trigger(), WHEN.replace(hour=9, minute=30)) == []
    assert vwap.maybe_enter(_trigger(), WHEN.replace(hour=15, minute=15)) == []


def test_stop_exit_closes_only_the_lane_qty(monkeypatch):
    trigger = _trigger()
    trade = {
        "trade_id": "vwap-trade-1",
        "ticker": "SPY",
        "strategy": "vwap_ema_pullback",
        "recommendation": "BUY",
        "hold_period": "intraday",
        "qty": 2,
        "entry_price": 50.0,
        "entry_date": "2026-12-07T10:25:00-05:00",
        "signal_breakdown_json": (
            '{"stop": 49.0, "target": 55.0, "bar_time": "2026-12-07T10:25:00-05:00"}'
        ),
    }
    trigger.tracker.get_open_trades.return_value = [trade]
    trigger.tracker.log_exit.return_value = -2.0
    trigger.broker.close_opened_qty.return_value = {
        "filled_avg_price": 48.5, "qty": 2, "status": "filled",
    }
    bars = pd.DataFrame(
        {"high": [50.2], "low": [48.4], "close": [48.6]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-07 10:30", tz=ET)]),
    )
    monkeypatch.setattr(vwap, "fetch_bars", lambda *args, **kwargs: {"SPY": bars})

    closed = vwap.manage_open_positions(trigger, WHEN)

    assert closed[0]["ticker"] == "SPY"
    trigger.broker.close_opened_qty.assert_called_once()
    assert trigger.broker.close_opened_qty.call_args.args[:3] == ("SPY", 2, "long")
    assert trigger.broker.close_opened_qty.call_args.kwargs["client_order_id"] == vwap_exit_id("vwap-trade-1")
    trigger.broker.close_position.assert_not_called()
    trigger.governance.evaluate_pause.assert_called_once()
    assert trigger.governance.evaluate_pause.call_args.args[0] == "vwap_ema_pullback"


def test_entry_reuses_buying_power_the_composite_pass_already_reduced(monkeypatch):
    trigger = _trigger()
    trigger._session_account = {"equity": 100000.0, "buying_power": 500.0}
    trigger._account_snapshot = lambda: {"equity": 100000.0, "buying_power": 50000.0}
    seen = []

    def gate(strategy, notional, account, now=None):
        seen.append(account["buying_power"])
        return False, "buying power is below the trade"

    trigger.governance.gate.side_effect = gate
    monkeypatch.setattr(vwap, "fetch_bars", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1]})})
    monkeypatch.setattr(vwap, "signals_for", lambda df, cfg, now: _signal())

    assert vwap.maybe_enter(trigger, WHEN) == []
    assert seen == [500.0]


def test_lane_does_not_enter_a_name_it_already_holds(monkeypatch):
    trigger = _trigger()
    trigger.tracker.get_open_trades.return_value = [{
        "ticker": "SPY", "strategy": "vwap_ema_pullback", "qty": 1, "entry_price": 50,
    }]
    monkeypatch.setattr(vwap, "fetch_bars", lambda *args, **kwargs: {"SPY": pd.DataFrame({"close": [1]})})
    monkeypatch.setattr(vwap, "signals_for", lambda df, cfg, now: _signal())
    assert vwap.maybe_enter(trigger, WHEN) == []
    trigger.broker.submit_market_buy.assert_not_called()
