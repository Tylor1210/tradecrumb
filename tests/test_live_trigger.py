"""
Tests for LiveDayTradeTrigger entry sizing logic (signal_engine.paper_trading.live_trigger).

Broker and tracker are mocked so these run with no network calls and no
real Alpaca credentials — they verify the BUY/SHORT decision + sizing math,
not the SDK integration itself (that's covered by manual testing against
the live paper account).
"""

from datetime import datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

from signal_engine.paper_trading.live_trigger import LiveDayTradeTrigger
from signal_engine.paper_trading.orders import composite_entry_id
from signal_engine.signals.composite import SignalReport

WHEN = datetime(2026, 12, 7, 10, 30, tzinfo=ZoneInfo("America/New_York"))


def _report(ticker: str, score: float) -> SignalReport:
    return SignalReport(
        ticker=ticker,
        date=datetime.now(),
        composite_score=score,
        recommendation="BUY" if score > 0 else "SHORT",
        confidence="MEDIUM",
    )


def _make_trigger(pt_config: dict = None) -> LiveDayTradeTrigger:
    """Construct without running __init__ so no real broker/tracker/db is touched."""
    pt_config = pt_config or {}
    trigger = LiveDayTradeTrigger.__new__(LiveDayTradeTrigger)
    trigger.pt_config = pt_config
    trigger.sig_config = {}
    trigger.wl_config = {}
    trigger.trade_size = float(pt_config.get("fixed_trade_size", 1000.0))
    trigger.execution_threshold = float(pt_config.get("execution_threshold", 0.55))
    trigger.max_positions = int(pt_config.get("max_positions", 10))
    trigger.tracker = MagicMock()
    trigger.broker = MagicMock()
    trigger.tracker.get_open_trades.return_value = []
    trigger.tracker.log_entry.return_value = "trade-id-1"
    return trigger


class TestEnterNewTradesBuy:
    def test_places_fixed_notional_buy(self, monkeypatch):
        trigger = _make_trigger()
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("AAPL", 0.7)], {"AAPL": 185.0}))
        trigger.broker.submit_market_buy.return_value = {"id": "order-1", "filled_avg_price": 185.0, "qty": 5.405}

        entered = trigger.enter_new_trades(WHEN)

        assert len(entered) == 1
        assert entered[0]["side"] == "BUY"
        trigger.broker.submit_market_buy.assert_called_once_with(
            "AAPL", notional=1000.0, client_order_id=composite_entry_id("20261207", "AAPL", "BUY"),
        )
        trigger.broker.submit_market_short.assert_not_called()


class TestEnterNewTradesShort:
    def test_places_qty_based_short(self, monkeypatch):
        trigger = _make_trigger()
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("XYZ", -0.7)], {"XYZ": 50.0}))
        trigger.broker.submit_market_short.return_value = {"id": "order-2", "filled_avg_price": 50.0, "qty": 20}

        entered = trigger.enter_new_trades(WHEN)

        assert len(entered) == 1
        assert entered[0]["side"] == "SHORT"
        # $1000 trade size / $50 share price = 20 whole shares (shorts can't use notional orders)
        trigger.broker.submit_market_short.assert_called_once_with(
            "XYZ", qty=20, client_order_id=composite_entry_id("20261207", "XYZ", "SHORT"),
        )

        log_kwargs = trigger.tracker.log_entry.call_args.kwargs
        assert log_kwargs["recommendation"] == "SHORT"
        assert log_kwargs["entry_price"] == 50.0

    def test_missing_fill_is_not_stored(self, monkeypatch):
        trigger = _make_trigger()
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("XYZ", -0.7)], {"XYZ": 50.0}))
        trigger.broker.submit_market_short.return_value = {"id": "order-2", "filled_avg_price": None, "qty": None}

        entered = trigger.enter_new_trades(WHEN)

        assert entered == []
        assert trigger.tracker.log_entry.call_args.kwargs["entry_price"] is None

    def test_skips_short_when_trade_size_cant_buy_one_share(self, monkeypatch):
        trigger = _make_trigger()
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("EXP", -0.9)], {"EXP": 5000.0}))

        entered = trigger.enter_new_trades(datetime.now())

        assert entered == []
        trigger.broker.submit_market_short.assert_not_called()

    def test_skips_short_when_no_reference_price(self, monkeypatch):
        trigger = _make_trigger()
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("NOPRICE", -0.9)], {}))

        entered = trigger.enter_new_trades(datetime.now())

        assert entered == []
        trigger.broker.submit_market_short.assert_not_called()


class TestEnterNewTradesLimits:
    def test_respects_open_position_slots(self, monkeypatch):
        trigger = _make_trigger({"max_positions": 1})
        trigger.tracker.get_open_trades.return_value = [{"ticker": "ALREADY_OPEN"}]
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("AAPL", 0.9)], {"AAPL": 100.0}))

        entered = trigger.enter_new_trades(datetime.now())

        assert entered == []
        trigger.broker.submit_market_buy.assert_not_called()

    def test_skips_tickers_already_open(self, monkeypatch):
        trigger = _make_trigger()
        trigger.tracker.get_open_trades.return_value = [{"ticker": "AAPL"}]
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("AAPL", 0.9)], {"AAPL": 100.0}))

        entered = trigger.enter_new_trades(datetime.now())

        assert entered == []
        trigger.broker.submit_market_buy.assert_not_called()

    def test_below_threshold_signals_are_ignored(self, monkeypatch):
        trigger = _make_trigger()
        monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("FLAT", 0.1)], {"FLAT": 100.0}))

        entered = trigger.enter_new_trades(datetime.now())

        assert entered == []


class TestBuyingPower:
    def test_later_order_sees_buying_power_already_spent(self, monkeypatch):
        trigger = _make_trigger()
        seen = []

        def gate(strategy, notional, account, now=None):
            seen.append(account["buying_power"])
            return True, ""

        trigger.governance = MagicMock()
        trigger.governance.gate.side_effect = gate
        trigger.broker.get_account.return_value = {"equity": 10000.0, "buying_power": 1500.0}
        monkeypatch.setattr(
            trigger, "_compute_signals",
            lambda now: ([_report("AAPL", 0.9), _report("MSFT", 0.8)], {"AAPL": 100.0, "MSFT": 100.0}),
        )
        trigger.broker.submit_market_buy.return_value = {
            "id": "order", "filled_avg_price": 100.0, "qty": 10, "status": "filled",
        }

        trigger.enter_new_trades(WHEN)

        assert seen == [1500.0, 500.0]


def test_another_lanes_position_does_not_block_the_ticker_but_uses_a_slot(monkeypatch):
    trigger = _make_trigger({"max_positions": 2})
    trigger.tracker.get_open_trades.return_value = [
        {"ticker": "SPY", "strategy": "vwap_ema_pullback"},
    ]
    monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("SPY", 0.9)], {"SPY": 100.0}))
    trigger.broker.submit_market_buy.return_value = {
        "id": "order-1", "filled_avg_price": 100.0, "qty": 10, "status": "filled",
    }

    entered = trigger.enter_new_trades(WHEN)

    assert [row["ticker"] for row in entered] == ["SPY"]


def test_another_lane_still_counts_toward_max_positions(monkeypatch):
    trigger = _make_trigger({"max_positions": 1})
    trigger.tracker.get_open_trades.return_value = [
        {"ticker": "QQQ", "strategy": "vwap_ema_pullback"},
    ]
    monkeypatch.setattr(trigger, "_compute_signals", lambda now: ([_report("AAPL", 0.9)], {"AAPL": 100.0}))

    assert trigger.enter_new_trades(WHEN) == []
    trigger.broker.submit_market_buy.assert_not_called()


def test_flatten_pause_uses_the_trades_own_strategy():
    trigger = _make_trigger()
    trigger.governance = MagicMock()
    when = WHEN.replace(hour=15, minute=45)
    trigger.tracker.get_open_trades.return_value = [{
        "hold_period": "intraday",
        "strategy": "vwap_ema_pullback",
        "ticker": "SPY",
        "qty": 2,
        "recommendation": "BUY",
        "entry_price": 500.0,
        "trade_id": "vwap-trade-9",
    }]
    trigger.broker.close_opened_qty.return_value = {
        "filled_avg_price": 501.0, "qty": 2, "status": "filled",
    }

    closed = trigger.exit_intraday_positions(when)

    assert [row["ticker"] for row in closed] == ["SPY"]
    from signal_engine.paper_trading.orders import vwap_exit_id
    assert trigger.broker.close_opened_qty.call_args.kwargs["client_order_id"] == vwap_exit_id("vwap-trade-9")
    trigger.governance.evaluate_pause.assert_called_once_with("vwap_ema_pullback", when)


def test_refresh_derives_notional_qty_and_drops_a_dead_order(tmp_path):
    from datetime import datetime as real_datetime

    from signal_engine.paper_trading.tracker import TradeTracker

    tracker = TradeTracker(tmp_path / "paper.db")
    now = real_datetime(2026, 12, 7, 10, 0)
    tracker.log_entry(
        ticker="AAPL", signal_date=now, entry_date=now, entry_price=None, qty=0, notional=1000,
        recommendation="BUY", composite_score=0.8, signal_breakdown={}, hold_period="intraday",
        trade_id="live-1", client_order_id="cd-1",
    )
    tracker.log_entry(
        ticker="MSFT", signal_date=now, entry_date=now, entry_price=None, qty=0, notional=1000,
        recommendation="BUY", composite_score=0.8, signal_breakdown={}, hold_period="intraday",
        trade_id="dead-1", client_order_id="cd-2",
    )
    trigger = _make_trigger()
    trigger.tracker = tracker

    def lookup(cid):
        if cid == "cd-1":
            return {"filled_avg_price": 40.0, "qty": None, "notional": 1000.0, "status": "filled"}
        return {"filled_avg_price": None, "qty": None, "status": "expired"}

    trigger.broker.get_order_by_client_id.side_effect = lookup
    trigger._refresh_pending_entries()

    filled = tracker.get_trade("live-1")
    assert filled["entry_price"] == 40
    assert filled["qty"] == 25
    assert filled["status"] == "OPEN"
    assert tracker.get_trade("dead-1")["status"] == "CANCELED"
    assert all(row["trade_id"] != "dead-1" for row in tracker.get_open_trades())
