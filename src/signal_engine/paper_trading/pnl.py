"""Dollar P&L for a paper trade.

Longs use the dollar notional. Shorts use shares times price, because a short
is sized in whole shares and the notional column can lag the fill.
"""

from typing import Optional


def capital_basis(
    notional: Optional[float],
    qty: Optional[float],
    price: Optional[float],
    is_short: bool,
) -> float:
    """Dollars of capital this fill deployed."""
    if is_short and qty and price:
        return abs(float(qty) * float(price))
    if notional:
        return abs(float(notional))
    if qty and price:
        return abs(float(qty) * float(price))
    return 0.0


def dollar_pnl(
    notional: Optional[float],
    outcome_pct: Optional[float],
    qty: Optional[float] = None,
    price: Optional[float] = None,
    is_short: bool = False,
) -> Optional[float]:
    """Dollar P&L = capital basis * outcome_pct / 100."""
    if outcome_pct is None:
        return None
    basis = capital_basis(notional, qty, price, is_short)
    return round(basis * float(outcome_pct) / 100.0, 2)
