"""Alpaca fills one order in pieces. A lane must record, and later close, all of them."""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from signal_engine.paper_trading.broker import PaperTradingBroker
from signal_engine.paper_trading.live_trigger import LiveDayTradeTrigger
from signal_engine.paper_trading.orders import close_fully, final_entry, share_qty
from signal_engine.weekend_swing import weekly_cycle
from signal_engine.weekend_swing.tracker import WeekendSwingTracker


class _Enum:
    """alpaca-py enums print as OrderStatus.PARTIALLY_FILLED."""
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return f"OrderStatus.{self.name}"


def _order(status, qty, price=13.07):
    return SimpleNamespace(id="o1", symbol="RIVN", side="buy", qty=None, filled_qty=qty, notional=1000, status=_Enum(status),
                           submitted_at=None, filled_at=None, filled_avg_price=price if qty else None)


# RIVN on 2026-12-21, as Alpaca recorded it.
RIVN = [_order("NEW", 0), _order("PARTIALLY_FILLED", 6, 13.05), _order("PARTIALLY_FILLED", 55), _order("FILLED", 76.489296636, 13.073594)]


def _broker(steps):
    broker = PaperTradingBroker.__new__(PaperTradingBroker)
    broker._client = MagicMock()
    broker._client.get_order_by_id.side_effect = lambda _id: steps.pop(0) if len(steps) > 1 else steps[0]
    broker._fill_delay_sec = 0
    return broker


def test_opening_waits_for_every_piece():
    order = _broker(list(RIVN))._with_fill(_order("NEW", 0))
    assert share_qty(order) == 76.489296636 and order["filled_avg_price"] == 13.073594


def test_an_order_loaded_part_filled_is_also_waited_for():
    assert share_qty(_broker(RIVN[2:])._with_fill(RIVN[1])) == 76.489296636


def test_a_fill_that_never_finishes_stops_waiting():
    broker = _broker([RIVN[1]])
    assert share_qty(broker._with_fill(_order("NEW", 0))) == 6
    assert broker._client.get_order_by_id.call_count < 100


def test_a_part_fill_that_was_canceled_is_final():
    broker = _broker([_order("CANCELED", 6)])
    assert share_qty(broker._with_fill(RIVN[1])) == 6 and broker._client.get_order_by_id.call_count == 1


@pytest.mark.parametrize("found, expected", [
    ({"status": "OrderStatus.FILLED", "filled_qty": 76.5, "filled_avg_price": 13.07}, (76.5, 13.07)),
    ({"status": "OrderStatus.CANCELED", "filled_qty": 8.0, "filled_avg_price": 13.0}, (8.0, 13.0)),
    ({"status": "OrderStatus.PARTIALLY_FILLED", "filled_qty": 8.0, "filled_avg_price": 13.0}, None),
    (None, (6.0, 13.05)),
])
def test_the_final_count_comes_from_the_opening_order(found, expected):
    broker = MagicMock()
    broker.get_order.return_value = found
    assert final_entry(broker, "o1", 6.0, 13.05) == expected
    broker.get_order.assert_called_once_with("o1")


def test_a_failed_lookup_returns_nothing_instead_of_raising():
    broker = _broker([RIVN[1]])
    broker._client.get_order_by_id.side_effect = RuntimeError("offline")
    assert broker.get_order("o1") is None


def _cycle(tmp_path, monkeypatch, entry):
    monkeypatch.setattr(weekly_cycle, "RegimeStore", lambda: None)
    tracker = WeekendSwingTracker(tmp_path / "w.db")
    signal = SimpleNamespace(
        ticker="RIVN", strategy="prior_week_breakout", direction="long", entry_price=10.0,
        stop_price=9.0, date=pd.Timestamp("2026-11-23 10:00"), breakdown={},
    )
    sid = tracker.log_triggered_signal(signal, "2026-11-23")
    tracker.submit_signal(sid, qty=6, notional=60, broker_trade_id="o1", entry_price=10.0)
    cycle = weekly_cycle.WeeklyCycle({}, {}, None, None, None, tracker, log=lambda _m: None, governance=None)
    cycle._broker = MagicMock()
    cycle._broker.get_order.return_value = entry
    cycle._broker.close_opened_qty.return_value = {"filled_avg_price": 11.0, "id": "c", "status": "filled"}
    return cycle, tracker, sid


def test_weekly_lane_corrects_an_old_count_before_closing(tmp_path, monkeypatch):
    cycle, tracker, sid = _cycle(tmp_path, monkeypatch, {"status": "filled", "filled_qty": 80.0, "filled_avg_price": 10.0})
    assert cycle._close(tracker.get_signal(sid), "friday_close", None) == 1
    assert cycle._broker.close_opened_qty.call_args.args[:3] == ("RIVN", 80.0, "long")
    row = tracker.get_signal(sid)
    assert row["qty"] == 80 and row["pnl_dollars"] == pytest.approx(80)


def test_weekly_lane_waits_while_the_opening_order_is_still_filling(tmp_path, monkeypatch):
    cycle, tracker, sid = _cycle(tmp_path, monkeypatch, {"status": "partially_filled", "filled_qty": 20.0, "filled_avg_price": 10.0})
    assert cycle._close(tracker.get_signal(sid), "stopped_out", None) == 0
    cycle._broker.close_opened_qty.assert_not_called()
    assert tracker.get_signal(sid)["status"] == "SUBMITTED"


def _day_trigger(entry):
    trigger = LiveDayTradeTrigger.__new__(LiveDayTradeTrigger)
    trigger.tracker, trigger.broker, trigger.governance = MagicMock(), MagicMock(), None
    trigger.tracker.get_open_trades.return_value = [{
        "hold_period": "intraday", "ticker": "AAPL", "trade_id": "o1",
        "qty": 1, "entry_price": 100, "recommendation": "BUY", "notional": 100,
    }]
    trigger.broker.get_order.return_value = entry
    trigger.broker.close_opened_qty.return_value = {"filled_avg_price": 110.0, "id": "x", "status": "filled"}
    trigger.tracker.log_exit.return_value = 10.0
    return trigger


def test_day_lane_corrects_the_count_before_closing():
    trigger = _day_trigger({"status": "filled", "filled_qty": 4.5, "filled_avg_price": 101.0})
    assert len(trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 50))) == 1
    assert trigger.broker.close_opened_qty.call_args.args[:3] == ("AAPL", 4.5, "long")
    trigger.tracker.update_fill.assert_called_once_with("o1", 101.0, 4.5, 454.5)


def test_day_lane_waits_while_the_opening_order_is_still_filling():
    trigger = _day_trigger({"status": "partially_filled", "filled_qty": 2.0, "filled_avg_price": 101.0})
    trigger.EXIT_LIMIT_SEC = 0
    assert trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 50)) == []
    trigger.broker.close_opened_qty.assert_not_called()


@pytest.mark.parametrize("status, closes", [("filled", True), ("partially_filled", False)])
def test_the_dashboard_close_button_uses_the_final_count(tmp_path, monkeypatch, status, closes):
    from fastapi import HTTPException

    from signal_engine.dashboard import server
    from signal_engine.paper_trading import broker as broker_module
    cycle, tracker, sid = _cycle(tmp_path, monkeypatch, {"status": status, "filled_qty": 80.0, "filled_avg_price": 10.0})
    monkeypatch.setattr(server, "WeekendSwingTracker", lambda: tracker)
    monkeypatch.setattr(broker_module, "PaperTradingBroker", lambda: cycle._broker)
    if closes:
        server.api_weekend_close(sid, server.WeekendSwingClose())
        assert cycle._broker.close_opened_qty.call_args.args[:3] == ("RIVN", 80.0, "long")
        assert tracker.get_signal(sid)["pnl_dollars"] == pytest.approx(80)
    else:
        with pytest.raises(HTTPException) as error:
            server.api_weekend_close(sid, server.WeekendSwingClose())
        assert error.value.status_code == 409 and tracker.get_signal(sid)["status"] == "SUBMITTED"


# --- Closing orders that do not cover the whole trade

class _Exits:
    """Remembers closing orders by id, like Alpaca: a used id cannot be sent again."""
    def __init__(self, known=(), results=()):
        self.orders, self.results, self.sent = dict(known), list(results), []

    def get_order_by_client_id(self, cid):
        return self.orders.get(cid)

    def close_opened_qty(self, symbol, qty, direction, client_order_id=None):
        assert client_order_id not in self.orders, "duplicate client_order_id"
        self.sent.append((client_order_id, qty))
        order = self.results.pop(0) if self.results else _done(qty)
        self.orders[client_order_id] = order
        return order


def _done(qty, price=11.0, status="filled"):
    return {"id": "x", "status": status, "filled_qty": qty, "qty": qty, "filled_avg_price": price if qty else None}


def _close(broker, qty=76.489296636):
    return close_fully(broker, lambda cid, n: broker.close_opened_qty("RIVN", n, "long", client_order_id=cid), "wsx-1", qty)


def test_an_earlier_smaller_exit_is_topped_up():
    broker = _Exits(known={"wsx-1": _done(6.0, price=10.0)})
    assert _close(broker) == pytest.approx((6*10+70.489296636*11)/76.489296636)
    assert broker.sent == [("wsx-1-2", 70.489296636)]


def test_an_exit_canceled_partway_is_topped_up():
    broker = _Exits(results=[_done(50.0, status="canceled")])
    assert _close(broker) == pytest.approx(11) and [q for _, q in broker.sent] == [76.489296636, 26.489296636]


@pytest.mark.parametrize("working", [_done(20.0, status="partially_filled"), _done(0, status="accepted")])
def test_a_working_exit_is_not_sent_twice_or_called_finished(working):
    broker = _Exits(results=[working])
    assert _close(broker) is None and _close(broker) is None and len(broker.sent) == 1


def test_an_exit_that_died_unfilled_is_replaced():
    broker = _Exits(results=[_done(0, status="OrderStatus.CANCELED")])
    assert _close(broker) == 11 and [q for _, q in broker.sent] == [76.489296636]*2


def test_weekly_trade_stays_open_until_the_whole_count_is_closed(tmp_path, monkeypatch):
    cycle, tracker, sid = _cycle(tmp_path, monkeypatch, {"status": "filled", "filled_qty": 80.0, "filled_avg_price": 10.0})
    cycle._broker.get_order_by_client_id.side_effect = lambda cid: _done(6.0) if cid == f"wsx-{sid}" else None
    cycle._broker.close_opened_qty.return_value = _done(20.0, status="partially_filled")
    assert cycle._close(tracker.get_signal(sid), "friday_close", None) == 0
    assert cycle._broker.close_opened_qty.call_args.args[1] == 74
    assert tracker.get_signal(sid)["status"] == "SUBMITTED"


def test_day_lane_retries_in_the_same_run_because_no_later_run_closes():
    trigger = _day_trigger(None)
    trigger.EXIT_RETRY_SEC = 0
    trigger.broker.get_order.side_effect = [
        {"status": "partially_filled", "filled_qty": 2.0, "filled_avg_price": 101.0},
        {"status": "filled", "filled_qty": 4.5, "filled_avg_price": 101.0},
    ]
    assert len(trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 50))) == 1
    assert trigger.broker.close_opened_qty.call_args.args[:3] == ("AAPL", 4.5, "long")
    trigger.tracker.log_exit.assert_called_once()


def test_a_retry_keeps_the_corrected_count_when_the_opening_order_is_unreadable():
    trigger = _day_trigger(None)
    trigger.EXIT_RETRY_SEC = 0
    trigger.broker.get_order.side_effect = [{"status": "filled", "filled_qty": 4.5, "filled_avg_price": 101.0}, None]
    trigger.broker.get_order_by_client_id.return_value = None
    trigger.broker.close_opened_qty.side_effect = [_done(0, status="accepted"), _done(4.5)]
    assert len(trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 50))) == 1
    assert [c.args[1] for c in trigger.broker.close_opened_qty.call_args_list] == [4.5, 4.5]


def _clock(monkeypatch, step):
    """Each sleep moves the clock by `step` seconds."""
    from signal_engine.paper_trading import live_trigger
    clock = {"t": 0.0}
    monkeypatch.setattr(live_trigger, "time", SimpleNamespace(
        monotonic=lambda: clock["t"], sleep=lambda _s: clock.update(t=clock["t"] + step)))
    return clock


def test_a_late_run_sends_nothing_after_the_market_closes(monkeypatch):
    clock = _clock(monkeypatch, 15)
    trigger = _day_trigger({"status": "partially_filled", "filled_qty": 2.0, "filled_avg_price": 101.0})
    asked = []
    trigger.broker.get_order.side_effect = lambda _id: asked.append(clock["t"]) or trigger.broker.get_order.return_value
    assert trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 58)) == []
    assert len(asked) > 1 and max(asked) < 120


def test_a_slow_first_trade_does_not_push_the_next_one_past_the_close(monkeypatch):
    clock = _clock(monkeypatch, 15)
    trigger = _day_trigger({"status": "filled", "filled_qty": 1.0, "filled_avg_price": 100.0})
    trade = trigger.tracker.get_open_trades.return_value[0]
    trigger.tracker.get_open_trades.return_value = [trade, {**trade, "ticker": "MSFT", "trade_id": "o2"}]
    trigger.broker.get_order_by_client_id.return_value = None

    def slow(_symbol, qty, _direction, client_order_id=None):
        clock["t"] += 40
        return _done(qty)
    trigger.broker.close_opened_qty.side_effect = slow
    closed = trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 59, 30))
    assert [t["ticker"] for t in closed] == ["AAPL"] and trigger.broker.close_opened_qty.call_count == 1


@pytest.mark.parametrize("first", [None, _done(0.5, status="canceled")])
def test_a_slow_lookup_cannot_push_an_order_past_the_close(monkeypatch, first):
    clock = _clock(monkeypatch, 15)
    trigger = _day_trigger({"status": "filled", "filled_qty": 1.0, "filled_avg_price": 100.0})
    found = [first]

    def lookup(_cid):
        clock["t"] += 40
        return found.pop() if found else None
    trigger.broker.get_order_by_client_id.side_effect = lookup
    assert trigger.exit_intraday_positions(datetime(2026, 12, 7, 15, 59, 30)) == []
    trigger.broker.close_opened_qty.assert_not_called()
    trigger.tracker.log_exit.assert_not_called()
