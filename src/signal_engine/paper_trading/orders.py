"""Deterministic paper-order ids.

Alpaca rejects a second order that reuses a client_order_id, so a job that
runs twice (or retries after a crash) cannot open the same trade twice.
Ids are at most 48 characters and use only letters, digits, hyphens, and
underscores.
"""

import re
from typing import Callable, Optional

_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def client_order_id(*parts: str) -> str:
    raw = "-".join(_UNSAFE.sub("", p) for p in parts if p)
    if not raw:
        raise ValueError("client_order_id needs at least one part")
    return raw[:48]


def composite_entry_id(day: str, ticker: str, side: str) -> str:
    """One composite day-trade entry per symbol, side, and session date."""
    return client_order_id("cd", day, ticker.upper(), side.upper())


def composite_exit_id(trade_id: str) -> str:
    return client_order_id("cdx", trade_id)


def weekend_entry_id(signal_id: str) -> str:
    return client_order_id("ws", signal_id)


def weekend_exit_id(signal_id: str) -> str:
    return client_order_id("wsx", signal_id)


def is_duplicate_client_order(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "client_order_id" in text or "duplicate" in text


def submit_or_load(broker, submit: Callable[[], dict], client_order_id: str) -> dict:
    """Submit, or load the existing order when the id was already used."""
    try:
        return submit()
    except Exception as exc:
        if not is_duplicate_client_order(exc):
            raise
        existing = broker.get_order_by_client_id(client_order_id) if broker else None
        if not existing:
            raise
        return existing


def require_fill_price(order: Optional[dict]) -> Optional[float]:
    """Real fill price, or None. Never substitutes 0."""
    if not order:
        return None
    price = order.get("filled_avg_price")
    if price is None:
        return None
    price = float(price)
    if price <= 0:
        return None
    return price
