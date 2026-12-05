"""Duplicate submits reuse one client_order_id and are rejected by the broker."""

import uuid

from signal_engine.paper_trading.orders import (
    client_order_id,
    composite_entry_id,
    composite_exit_id,
    is_duplicate_client_order,
    place_order,
    submit_or_load,
    weekend_entry_id,
    weekend_exit_id,
)


def test_ids_are_deterministic_and_short_enough():
    assert composite_entry_id("20261207", "aapl", "buy") == "cd-20261207-AAPL-BUY"
    assert composite_entry_id("20261207", "aapl", "buy") == composite_entry_id("20261207", "AAPL", "BUY")
    signal_id = str(uuid.uuid4())
    assert weekend_entry_id(signal_id) == weekend_entry_id(signal_id)
    assert len(weekend_entry_id(signal_id)) <= 48
    assert len(weekend_exit_id(signal_id)) <= 48
    assert len(composite_exit_id(signal_id)) <= 48
    assert set(client_order_id("cd", "20261207", "AAPL", "BUY")) <= set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    )


def test_duplicate_client_order_loads_the_existing_order():
    class Broker:
        def __init__(self):
            self.submits = 0

        def submit(self):
            self.submits += 1
            raise RuntimeError("client_order_id must be unique")

        def get_order_by_client_id(self, cid):
            return {"id": "existing", "filled_avg_price": 12.5, "client_order_id": cid}

    broker = Broker()
    order = submit_or_load(broker, broker.submit, "cd-20261207-AAPL-BUY")
    assert broker.submits == 1
    assert order["id"] == "existing"
    assert order["filled_avg_price"] == 12.5
    assert is_duplicate_client_order(RuntimeError("client_order_id must be unique"))


def test_expired_order_is_replaced_with_a_new_id():
    class Broker:
        def __init__(self):
            self.sent = []

        def sell(self, cid):
            self.sent.append(cid)
            if cid == "cdx-t1":
                raise RuntimeError("client_order_id must be unique")
            return {"id": "new", "filled_avg_price": 10.0, "status": "filled", "qty": 1}

        def get_order_by_client_id(self, cid):
            return {"id": "old", "status": "expired", "filled_avg_price": None}

    broker = Broker()
    order = place_order(broker, broker.sell, "cdx-t1")
    assert order["filled_avg_price"] == 10.0
    assert broker.sent == ["cdx-t1", "cdx-t1-2"]


def test_broker_source_stays_on_the_paper_endpoint():
    from pathlib import Path
    source = Path("src/signal_engine/paper_trading/broker.py").read_text()
    assert "paper=True" in source
    assert "paper=False)" not in source
    assert "https://api.alpaca.markets" not in source
