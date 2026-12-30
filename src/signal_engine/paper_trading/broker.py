"""
Alpaca Paper Trading broker wrapper.

⚠️ SAFETY: This module ONLY uses paper-api.alpaca.markets.
Live order execution is NEVER implemented in signal-engine.
The paper=True flag in TradingClient is enforced unconditionally.

Uses separate environment variables from live keys:
  ALPACA_PAPER_API_KEY
  ALPACA_PAPER_SECRET_KEY

These should be the keys from your Alpaca PAPER account,
not your live brokerage account.
"""

import logging
import os
import time
from typing import Optional

from dotenv import load_dotenv

from signal_engine.paper_trading.orders import order_is_filling

load_dotenv()

logger = logging.getLogger(__name__)

# Safety constant — this URL is what alpaca-py uses when paper=True
_PAPER_BASE_URL = "https://paper-api.alpaca.markets"

# Market orders fill asynchronously. Poll a few times so the stored price
# is the broker's filled_avg_price rather than a zero placeholder.
_FILL_ATTEMPTS = 8
_FILL_DELAY_SEC = 0.25
# WHY longer: the first piece already has a price, but the rest can take several
# seconds. Recording only that piece left shares behind when the lane closed.
_PARTIAL_ATTEMPTS = 60


class PaperTradingBroker:
    """
    Alpaca paper trading broker.

    Provides:
      - get_account()          — paper account info
      - submit_market_buy()    — paper market buy
      - submit_market_sell()   — paper market sell
      - get_positions()        — current open positions
      - close_opened_qty()     — close only the shares one lane opened
      - close_position()       — close every share of a symbol (do not use from a lane)

    All methods use the paper endpoint. No live order routing ever occurs.
    """

    def __init__(self) -> None:
        api_key = os.getenv("ALPACA_PAPER_API_KEY")
        secret_key = os.getenv("ALPACA_PAPER_SECRET_KEY")

        if not api_key or not secret_key:
            raise EnvironmentError(
                "ALPACA_PAPER_API_KEY and ALPACA_PAPER_SECRET_KEY must be set in .env\n"
                "These are your Alpaca PAPER account keys (not live trading keys).\n"
                "Get them at: https://app.alpaca.markets/ → Paper account → API Keys"
            )

        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        # paper=True is hardcoded — never use paper=False here
        self._client = TradingClient(api_key, secret_key, paper=True)
        self._MarketOrderRequest = MarketOrderRequest
        self._OrderSide = OrderSide
        self._TimeInForce = TimeInForce
        self._fill_attempts = _FILL_ATTEMPTS
        self._fill_delay_sec = _FILL_DELAY_SEC

        logger.info("Paper trading broker initialized (endpoint: %s)", _PAPER_BASE_URL)

    def get_account(self) -> dict:
        """Get paper account info (portfolio value, buying power, cash)."""
        account = self._client.get_account()
        return {
            "id": str(account.id),
            "status": str(account.status),
            "buying_power": float(account.buying_power),
            "cash": float(account.cash),
            "portfolio_value": float(account.portfolio_value),
            "equity": float(account.equity),
            "last_equity": float(account.last_equity),
            "paper": True,  # explicit flag
        }

    def submit_market_buy(
        self,
        symbol: str,
        notional: Optional[float] = None,
        qty: Optional[float] = None,
        client_order_id: Optional[str] = None,
    ) -> dict:
        """
        Submit a paper market buy order.

        Provide either notional (dollar amount) or qty (shares).
        `client_order_id` is sent through so a repeat submit is rejected.
        """
        if notional is None and qty is None:
            raise ValueError("Provide either notional (dollars) or qty (shares)")
        return self._submit_market(
            symbol, self._OrderSide.BUY, notional=notional, qty=qty, client_order_id=client_order_id,
        )

    def submit_market_sell(
        self,
        symbol: str,
        qty: float,
        client_order_id: Optional[str] = None,
    ) -> dict:
        """Submit a paper market sell for a specified quantity (closing a long)."""
        return self._submit_market(
            symbol, self._OrderSide.SELL, qty=qty, client_order_id=client_order_id,
        )

    def submit_market_short(
        self,
        symbol: str,
        qty: float,
        client_order_id: Optional[str] = None,
    ) -> dict:
        """
        Open a paper short position (a sell order with no existing long position).

        Requires the paper account to have margin/shorting enabled for the
        symbol — true by default for marginable symbols on a standard Alpaca
        paper account. Requires whole-share qty; Alpaca does not support
        notional (fractional) orders on the sell side.
        """
        return self._submit_market(
            symbol, self._OrderSide.SELL, qty=qty, client_order_id=client_order_id,
        )

    def close_opened_qty(
        self,
        symbol: str,
        qty: float,
        direction: str,
        client_order_id: Optional[str] = None,
    ) -> dict:
        """
        Close only the shares this lane opened.

        A long is closed with a sell of `qty`. A short is closed with a buy of
        `qty`. This does not call close_position, which would flatten every
        share of the symbol, including another lane's lot.
        """
        amount = float(qty or 0)
        if amount <= 0:
            raise ValueError(f"refusing to close {symbol}: this lane opened qty {qty}")
        side = (direction or "").lower()
        if side in {"short", "sell"}:
            return self._submit_market(
                symbol, self._OrderSide.BUY, qty=amount, client_order_id=client_order_id,
            )
        if side in {"long", "buy"}:
            return self._submit_market(
                symbol, self._OrderSide.SELL, qty=amount, client_order_id=client_order_id,
            )
        raise ValueError(f"unknown direction {direction!r}")

    def _submit_market(
        self,
        symbol: str,
        side,
        notional: Optional[float] = None,
        qty: Optional[float] = None,
        client_order_id: Optional[str] = None,
    ) -> dict:
        kwargs: dict = {
            "symbol": symbol,
            "side": side,
            "time_in_force": self._TimeInForce.DAY,
        }
        if client_order_id:
            kwargs["client_order_id"] = client_order_id
        if notional is not None:
            kwargs["notional"] = round(float(notional), 2)
        else:
            kwargs["qty"] = qty
        request = self._MarketOrderRequest(**kwargs)
        logger.info(
            "Submitting paper order: %s side=%s notional=%s qty=%s client_order_id=%s",
            symbol, side, notional, qty, client_order_id,
        )
        return self._with_fill(self._client.submit_order(request))

    def _with_fill(self, order) -> dict:
        """Return the order dict, polling until every piece of the order has filled."""
        result = self._order_to_dict(order)
        if result.get("filled_avg_price") and not order_is_filling(result):
            return result
        order_id = result.get("id")
        if not order_id:
            return result
        delay = getattr(self, "_fill_delay_sec", _FILL_DELAY_SEC)
        attempts = getattr(self, "_fill_attempts", _FILL_ATTEMPTS)
        last = result
        tries = 0
        while tries < (_PARTIAL_ATTEMPTS if order_is_filling(last) else attempts):
            tries += 1
            if delay:
                time.sleep(delay)
            try:
                last = self._order_to_dict(self._client.get_order_by_id(order_id))
            except Exception as exc:
                logger.warning("fill poll failed for %s: %s", order_id, exc)
                continue
            if last.get("filled_avg_price") and not order_is_filling(last):
                return last
            status = str(last.get("status") or "").lower()
            if any(word in status for word in ("cancel", "reject", "expire")):
                return last
        return last

    def get_order_by_client_id(self, client_order_id: str) -> Optional[dict]:
        """Load an order already accepted under this client_order_id, if the broker has it."""
        getter = getattr(self._client, "get_order_by_client_id", None)
        if getter is None or not client_order_id:
            return None
        try:
            return self._with_fill(getter(client_order_id))
        except Exception as exc:
            logger.warning("could not load order %s: %s", client_order_id, exc)
            return None

    def get_order(self, order_id: str) -> Optional[dict]:
        """The order as the broker has it now, or None when it cannot be read."""
        try:
            return self._order_to_dict(self._client.get_order_by_id(order_id))
        except Exception as exc:
            logger.warning("could not read order %s: %s", order_id, exc)
            return None

    def get_positions(self) -> list[dict]:
        """Return all current open positions in the paper account."""
        try:
            positions = self._client.get_all_positions()
        except Exception as exc:
            logger.warning("Could not fetch positions: %s", exc)
            return []

        return [
            {
                "symbol": p.symbol,
                "qty": float(p.qty),
                "side": str(p.side),
                "avg_entry_price": float(p.avg_entry_price),
                "current_price": float(p.current_price) if p.current_price else None,
                "unrealized_pl": float(p.unrealized_pl) if p.unrealized_pl else None,
                "unrealized_plpc": float(p.unrealized_plpc) if p.unrealized_plpc else None,
                "market_value": float(p.market_value) if p.market_value else None,
            }
            for p in positions
        ]

    def close_position(self, symbol: str) -> dict:
        """
        Close every share of a symbol in the paper account.

        Lanes must use close_opened_qty instead. This flattens the symbol,
        which would also close a position opened by the other lane.
        """
        logger.info("Closing entire paper position: %s", symbol)
        order = self._client.close_position(symbol)
        return self._with_fill(order)

    def get_open_orders(self) -> list[dict]:
        """Return all open (pending) orders."""
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus

        request = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        orders = self._client.get_orders(filter=request)
        return [self._order_to_dict(o) for o in orders]

    def _order_to_dict(self, order) -> dict:
        """Convert an Alpaca order object to a plain dict."""
        return {
            "id": str(order.id),
            "symbol": order.symbol,
            "side": str(order.side),
            "order_type": str(order.order_type) if hasattr(order, "order_type") else "market",
            "qty": float(order.qty) if getattr(order, "qty", None) else (
                float(order.filled_qty) if getattr(order, "filled_qty", None) else None
            ),
            "filled_qty": float(order.filled_qty) if getattr(order, "filled_qty", None) else None,
            "notional": float(order.notional) if getattr(order, "notional", None) else None,
            "status": str(order.status),
            "submitted_at": order.submitted_at.isoformat() if order.submitted_at else None,
            "filled_at": order.filled_at.isoformat() if order.filled_at else None,
            "filled_avg_price": float(order.filled_avg_price) if order.filled_avg_price else None,
            "paper": True,
        }
