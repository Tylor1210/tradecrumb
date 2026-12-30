"""Keep two paper lanes from taking opposite sides of the same symbol.

The broker nets every share of a symbol into one position. A long in one
lane and a short in another cancel at the broker, and a later close of
either lane then buys or sells shares the other lane still thinks it holds.
Same-side lots can share a symbol: each lane closes only the quantity it
opened.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


class LaneBookError(Exception):
    """The other lane's book exists but could not be read."""


def trade_side(trade: dict) -> str:
    rec = str(trade.get("recommendation") or trade.get("direction") or "BUY").upper()
    if rec in {"SHORT", "SELL", "S"}:
        return "short"
    return "long"


def opposite_side_held(
    ticker: str,
    intended: str,
    paper_trades: Optional[Iterable[dict]] = None,
    weekend_signals: Optional[Iterable[dict]] = None,
) -> bool:
    """True when another open lot on `ticker` is the other side of `intended`."""
    want = "short" if str(intended).lower() in {"short", "sell"} else "long"
    symbol = str(ticker).upper()
    for trade in paper_trades or []:
        if str(trade.get("ticker") or "").upper() != symbol:
            continue
        if trade_side(trade) != want:
            return True
    for signal in weekend_signals or []:
        if str(signal.get("ticker") or "").upper() != symbol:
            continue
        if trade_side(signal) != want:
            return True
    return False


def weekend_submitted(db_path: Optional[Path] = None) -> list:
    """Open weekly-lane lots. Missing book means none. A read error raises."""
    from signal_engine.weekend_swing.tracker import DEFAULT_DB_PATH, WeekendSwingTracker

    path = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
    if not path.exists():
        return []
    try:
        return WeekendSwingTracker(path).get_signals(status="SUBMITTED")
    except Exception as exc:
        logger.warning("could not read weekly-lane positions: %s", exc)
        raise LaneBookError("weekly-lane book unreadable") from exc


def paper_open_trades(db_path: Optional[Path] = None) -> list:
    """Open day-trade and RSI(2) lots. Missing book means none. A read error raises."""
    from signal_engine.paper_trading.tracker import DEFAULT_DB_PATH, TradeTracker

    path = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
    if not path.exists():
        return []
    try:
        return TradeTracker(path).get_open_trades()
    except Exception as exc:
        logger.warning("could not read paper-lane positions: %s", exc)
        raise LaneBookError("paper-lane book unreadable") from exc
