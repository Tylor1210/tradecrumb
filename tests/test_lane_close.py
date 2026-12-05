"""A lane closes only the shares it opened."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from signal_engine.paper_trading.broker import PaperTradingBroker
from signal_engine.paper_trading.live_trigger import LiveDayTradeTrigger
from signal_engine.weekend_swing import weekly_cycle
from signal_engine.weekend_swing.tracker import WeekendSwingTracker


class _Req:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Side:
    BUY = "buy"
    SELL = "sell"


class _TIF:
    DAY = "day"


class _Client:
    def __init__(self):
        self.requests = []
        self._orders = {}
        self.n = 0

    def submit_order(self, request):
        self.n += 1
        order = SimpleNamespace(
            id=f"o{self.n}", symbol=request.symbol, side=request.side, order_type="market",
            qty=getattr(request, "qty", None), notional=getattr(request, "notional", None),
            status="accepted", submitted_at=None, filled_at=None, filled_avg_price=None,
            client_order_id=getattr(request, "client_order_id", None),
        )
        self.requests.append(request)
        self._orders[order.id] = order
        return order

    def get_order_by_id(self, order_id):
        order = self._orders[order_id]
        order.filled_avg_price = 101.25
        order.qty = order.qty or 4
        order.status = "filled"
        return order

    def close_position(self, symbol):
        raise AssertionError(f"close_position would flatten every {symbol} share")


def _broker():
    broker = PaperTradingBroker.__new__(PaperTradingBroker)
    broker._client = _Client()
    broker._MarketOrderRequest = _Req
    broker._OrderSide = _Side
    broker._TimeInForce = _TIF
    broker._fill_attempts = 2
    broker._fill_delay_sec = 0
    return broker


def test_long_close_sells_only_that_qty():
    broker = _broker()
    order = broker.close_opened_qty("AAPL", 4, "long", client_order_id="cdx-t1")
    request = broker._client.requests[0]
    assert request.side == "sell"
    assert request.qty == 4
    assert request.client_order_id == "cdx-t1"
    assert order["filled_avg_price"] == 101.25


def test_short_close_buys_only_that_qty():
    broker = _broker()
    broker.close_opened_qty("XYZ", 3, "short", client_order_id="wsx-s1")
    request = broker._client.requests[0]
    assert request.side == "buy"
    assert request.qty == 3


def test_fill_poll_keeps_going_after_a_lookup_error():
    broker = _broker()
    real = broker._client.get_order_by_id
    calls = {"n": 0}

    def flaky(order_id):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("temporary")
        return real(order_id)

    broker._client.get_order_by_id = flaky
    order = broker.submit_market_buy("AAPL", notional=100)
    assert order["filled_avg_price"] == 101.25
    assert calls["n"] >= 2


def test_refuses_to_close_without_a_lane_qty():
    broker = _broker()
    try:
        broker.close_opened_qty("AAPL", 0, "long")
    except ValueError as exc:
        assert "qty" in str(exc)
    else:
        raise AssertionError("expected a refusal")
    assert broker._client.requests == []


def test_day_lane_exit_does_not_flatten_the_symbol():
    trigger = LiveDayTradeTrigger.__new__(LiveDayTradeTrigger)
    trigger.tracker = MagicMock()
    trigger.broker = MagicMock()
    trigger.governance = None
    trigger.tracker.get_open_trades.return_value = [{
        "hold_period": "intraday", "ticker": "AAPL", "trade_id": "trade-1",
        "qty": 4, "entry_price": 100, "recommendation": "BUY", "notional": 400,
    }]
    trigger.broker.close_opened_qty.return_value = {"filled_avg_price": 110.0, "id": "x"}
    trigger.tracker.log_exit.return_value = 10.0

    closed = trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 50))

    assert closed[0]["ticker"] == "AAPL"
    trigger.broker.close_opened_qty.assert_called_once()
    assert trigger.broker.close_opened_qty.call_args.args[:3] == ("AAPL", 4.0, "long")
    trigger.broker.close_position.assert_not_called()


def test_weekend_lane_close_uses_its_own_qty(tmp_path, monkeypatch):
    monkeypatch.setattr(weekly_cycle, "RegimeStore", lambda: None)
    tracker = WeekendSwingTracker(tmp_path / "w.db")
    signal = SimpleNamespace(
        ticker="AAPL", strategy="prior_week_breakout", direction="long", entry_price=100.0,
        stop_price=98.0, date=pd.Timestamp("2026-11-23 10:00"), breakdown={},
    )
    sid = tracker.log_triggered_signal(signal, "2026-11-23")
    tracker.submit_signal(sid, qty=7, notional=700, broker_trade_id="b", entry_price=100)
    cycle = weekly_cycle.WeeklyCycle({}, {}, None, None, None, tracker, log=lambda _m: None, governance=None)
    cycle._broker = MagicMock()
    cycle._broker.close_opened_qty.return_value = {"filled_avg_price": 103.0, "id": "c"}

    assert cycle._close(tracker.get_signal(sid), "friday_close", None) == 1
    assert cycle._broker.close_opened_qty.call_args.args[:3] == ("AAPL", 7.0, "long")
    cycle._broker.close_position.assert_not_called()
    assert tracker.get_signal(sid)["status"] == "CLOSED"
    assert tracker.get_signal(sid)["pnl_dollars"] == 21.0  # 3% of $700
