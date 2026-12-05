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


def vwap_entry_id(day: str, ticker: str, side: str, bar_hhmm: str) -> str:
    """One VWAP/EMA entry per symbol, side, session date, and signal bar."""
    return client_order_id("vw", day, ticker.upper(), side.upper(), bar_hhmm)


def vwap_exit_id(trade_id: str) -> str:
    return client_order_id("vwx", trade_id)


def is_duplicate_client_order(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "client_order_id" in text or "duplicate" in text


def submit_or_load(broker, submit: Callable[[], dict], client_order_id: str) -> dict:
    """Submit, or load the existing order when the id was already used."""
    try:
        order = dict(submit() or {})
        order["newly_sent"] = True
        order.setdefault("client_order_id", client_order_id)
        return order
    except Exception as exc:
        if not is_duplicate_client_order(exc):
            raise
        existing = broker.get_order_by_client_id(client_order_id) if broker else None
        if not existing:
            raise
        order = dict(existing)
        order["newly_sent"] = False
        order.setdefault("client_order_id", client_order_id)
        return order


def order_is_dead(order: Optional[dict]) -> bool:
    """True when the broker will not fill this order."""
    if not order:
        return False
    status = str(order.get("status") or "").lower()
    return any(word in status for word in ("cancel", "reject", "expire", "suspend"))


def place_order(broker, make_submit: Callable[[str], dict], base_id: str, attempts: int = 8) -> dict:
    """
    Submit `base_id`, or the next suffix when that order died without a fill.

    A working or filled order is returned as-is so a later poll cannot open
    a second position. A canceled or expired order burns its id forever, so
    the next suffix is a new order.
    """
    last: dict = {}
    for n in range(attempts):
        cid = base_id if n == 0 else client_order_id(base_id, str(n + 1))
        order = submit_or_load(broker, lambda cid=cid: make_submit(cid), cid)
        last = order
        if require_fill_price(order) or not order_is_dead(order):
            return order
    return last


def share_qty(order: Optional[dict], notional: Optional[float] = None) -> float:
    """Shares filled. Notional orders often omit qty and only send filled_qty, or neither."""
    if not order:
        return 0.0
    for key in ("filled_qty", "qty"):
        raw = order.get(key)
        if raw in (None, ""):
            continue
        try:
            amount = float(raw)
        except (TypeError, ValueError):
            continue
        if amount > 0:
            return amount
    price = require_fill_price(order)
    basis = order.get("notional") if order.get("notional") else notional
    if price and basis:
        try:
            return float(basis) / price
        except (TypeError, ValueError):
            return 0.0
    return 0.0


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
