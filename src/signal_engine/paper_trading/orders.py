"""Deterministic paper-order ids.

Alpaca rejects a second order that reuses a client_order_id, so a job that
runs twice (or retries after a crash) cannot open the same trade twice.
Ids are at most 48 characters and use only letters, digits, hyphens, and
underscores.
"""

import logging
import re
from typing import Callable, Optional

logger = logging.getLogger(__name__)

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


def rsi2_entry_id(day: str, ticker: str) -> str:
    """One RSI(2) entry per symbol and session date."""
    return client_order_id("r2", day, ticker.upper())


def rsi2_exit_id(trade_id: str) -> str:
    return client_order_id("r2x", trade_id)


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


def order_is_filling(order: Optional[dict]) -> bool:
    """True when some shares have filled and more may follow."""
    return "partial" in str((order or {}).get("status") or "").lower()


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


def close_fully(broker, send: Callable[[str, float], dict], base_id: str, qty: float, attempts: int = 8) -> Optional[float]:
    """
    Close `qty` shares and return the average price, or None while any are still open.

    Adds up every closing order already sent for this trade (`base_id`, `base_id-2`, ...)
    and sends only what is missing, so an earlier order for fewer shares, or one
    canceled partway, cannot end the trade with shares left over.
    """
    closed, value = 0.0, 0.0
    for n in range(attempts):
        cid = base_id if n == 0 else client_order_id(base_id, str(n + 1))
        left = round(qty - closed, 9)       # Alpaca keeps nine decimals
        # Look first: resending a used id could be refused for lack of shares before it is refused as a duplicate.
        order = broker.get_order_by_client_id(cid)
        if not isinstance(order, dict):
            order = submit_or_load(broker, lambda cid=cid, left=left: send(cid, left), cid)
        price = require_fill_price(order)
        if order_is_filling(order) or (price is None and not order_is_dead(order)):
            return None
        if price:
            filled = share_qty(order) or left
            closed += filled
            value += filled * price
        if qty - closed < 1e-6:
            return value / closed
    logger.error("%s: %s of %s shares still open after %s closing orders", base_id, qty - closed, qty, attempts)
    return None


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


def final_entry(broker, order_id: Optional[str], qty: float, price: float) -> Optional[tuple]:
    """
    Shares and average price the opening order ended with, or None while it is still filling.

    Read again at close time because the recorded count can be from a part fill.
    If the order cannot be read, the recorded values are used: closing most of a
    position is safer than not closing it.
    """
    order = broker.get_order(order_id) if order_id else None
    if not isinstance(order, dict):
        logger.warning("opening order %s not readable; closing the recorded %s shares", order_id, qty)
        return qty, price
    if order_is_filling(order):
        return None
    final_price, final_qty = require_fill_price(order), float(order.get("filled_qty") or 0)
    return (final_qty, final_price) if final_price and final_qty > 0 else (qty, price)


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
