"""Alpaca fills one order in pieces. A lane must record, and later close, all of them."""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from signal_engine.paper_trading.broker import PaperTradingBroker
from signal_engine.paper_trading.live_trigger import LiveDayTradeTrigger
from signal_engine.paper_trading.orders import final_entry, share_qty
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
