"""Daily RSI(2) pullback for SPY and QQQ.

Buy in the 15:45-15:55 ET window when RSI(2) is under 10 and the close is
above the 200-day average. Long only. Exit when the close is back above the
5-day average, after five trading days, or at a 5% stop. The hold is
multi-day, so the 15:45 day-trade flatten does not close it.

Paper only. Orders go through the same broker the live loop already uses.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from signal_engine.paper_trading.lanes import LaneBookError, opposite_side_held, weekend_submitted
from signal_engine.paper_trading.orders import (
    client_order_id,
    close_fully,
    final_entry,
    order_is_dead,
    order_is_filling,
    place_order,
    require_fill_price,
    rsi2_entry_id,
    rsi2_exit_id,
    share_qty,
)

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
STRATEGY = "rsi2_pullback"

DEFAULTS = {
    "enabled": False,
    "trade_size": 1000.0,
    "symbols": ["SPY", "QQQ"],
    "rsi_period": 2,
    "rsi_entry_below": 10.0,
    "trend_sma": 200,
    "exit_sma": 5,
    "max_hold_trading_days": 5,
    "stop_pct": 5.0,
    "entry_window_start_et": "15:45",
    "entry_window_end_et": "15:55",
}


def load_cfg(pt_config: Optional[dict]) -> dict:
    cfg = dict(DEFAULTS)
    raw = (pt_config or {}).get(STRATEGY) or {}
    for key, value in raw.items():
        if value is not None:
            cfg[key] = value
    cfg["enabled"] = bool(cfg["enabled"])
    cfg["trade_size"] = float(cfg["trade_size"])
    cfg["rsi_period"] = int(cfg["rsi_period"])
    cfg["rsi_entry_below"] = float(cfg["rsi_entry_below"])
    cfg["trend_sma"] = int(cfg["trend_sma"])
    cfg["exit_sma"] = int(cfg["exit_sma"])
    cfg["max_hold_trading_days"] = int(cfg["max_hold_trading_days"])
    cfg["stop_pct"] = float(cfg["stop_pct"])
    cfg["symbols"] = [str(symbol).upper() for symbol in (cfg["symbols"] or ["SPY", "QQQ"])]
    return cfg


def to_et(ts) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        return stamp.tz_localize(ET)
    return stamp.tz_convert(ET)


def index_et(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        return idx.tz_localize(ET)
    return idx.tz_convert(ET)


def _hhmm(text: str) -> int:
    hour, minute = (int(part) for part in str(text).split(":"))
    return hour * 60 + minute


def in_entry_window(ts, cfg: dict) -> bool:
    et = to_et(ts)
    if et.weekday() >= 5:
        return False
    minute = et.hour * 60 + et.minute
    return _hhmm(cfg["entry_window_start_et"]) <= minute <= _hhmm(cfg["entry_window_end_et"])


def rsi(close: pd.Series, period: int = 2) -> pd.Series:
    """Wilder RSI. A run of gains with no losses is 100."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    value = 100 - (100 / (1 + rs))
    return value.where(avg_loss != 0, 100.0)


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if df is None or df.empty:
        return df.iloc[0:0] if df is not None else pd.DataFrame()
    out = df.copy()
    out.index = index_et(out.index)
    close = out["close"].astype(float)
    out["rsi"] = rsi(close, cfg["rsi_period"])
    out["sma_trend"] = close.rolling(cfg["trend_sma"]).mean()
    out["sma_exit"] = close.rolling(cfg["exit_sma"]).mean()
    return out


def _stop_price(entry: float, cfg: dict) -> float:
    return entry * (1.0 - cfg["stop_pct"] / 100.0)


def _pnl(entry: float, exit_price: float, trade_size: float) -> float:
    if entry <= 0:
        return 0.0
    return trade_size * (exit_price - entry) / entry


def _sessions_held(index, entry_day, today) -> int:
    days = index_et(index).date
    return sum(1 for day in days if entry_day < day <= today)


def simulate(df: pd.DataFrame, cfg: dict, trade_size: float = 1000.0) -> list[dict]:
    """One long at a time. A stop is filled before a same-day average exit."""
    prepared = prepare(df, cfg)
    trades = []
    position = None
    if prepared.empty:
        return trades
    for i, (ts, row) in enumerate(prepared.iterrows()):
        today = to_et(ts).date()
        if position is not None:
            stop = position["stop"]
            held = i - position["i"]
            exit_price = None
            reason = None
            if float(row["open"]) <= stop:
                exit_price, reason = float(row["open"]), "stop"
            elif float(row["low"]) <= stop:
                exit_price, reason = stop, "stop"
            elif pd.notna(row["sma_exit"]) and float(row["close"]) > float(row["sma_exit"]) and held >= 1:
                exit_price, reason = float(row["close"]), "sma"
            elif held >= cfg["max_hold_trading_days"]:
                exit_price, reason = float(row["close"]), "time"
            if exit_price is not None:
                trades.append({
                    "entry_time": position["time"],
                    "exit_time": to_et(ts),
                    "entry": position["entry"],
                    "exit": exit_price,
                    "reason": reason,
                    "pnl": round(_pnl(position["entry"], exit_price, trade_size), 2),
                })
                position = None
                continue
        if position is not None or pd.isna(row["rsi"]) or pd.isna(row["sma_trend"]):
            continue
        if float(row["rsi"]) < cfg["rsi_entry_below"] and float(row["close"]) > float(row["sma_trend"]):
            entry = float(row["close"])
            position = {"time": to_et(ts), "entry": entry, "stop": _stop_price(entry, cfg), "i": i}
    if position is not None:
        last = prepared.iloc[-1]
        trades.append({
            "entry_time": position["time"],
            "exit_time": to_et(prepared.index[-1]),
            "entry": position["entry"],
            "exit": float(last["close"]),
            "reason": "end",
            "pnl": round(_pnl(position["entry"], float(last["close"]), trade_size), 2),
        })
    return trades


def _stats(trades: list[dict]) -> dict:
    closed = [trade for trade in trades if trade["reason"] != "end"]
    count = len(closed)
    wins = sum(1 for trade in closed if trade["pnl"] > 0)
    return {
        "trade_count": count,
        "win_rate_pct": round(wins / count * 100.0, 2) if count else None,
        "pnl_dollars": round(sum(trade["pnl"] for trade in closed), 2),
        "open_marks": len(trades) - count,
    }


def run_backtest(frames: dict, cfg: Optional[dict] = None, trade_size: float = 1000.0) -> dict:
    cfg = cfg or load_cfg({STRATEGY: {"enabled": True}})
    size = float(cfg.get("trade_size") or trade_size)
    by_symbol = {}
    trades = []
    first = last = None
    for symbol, df in frames.items():
        symbol_trades = simulate(df, cfg, size)
        for trade in symbol_trades:
            trade["symbol"] = symbol
            if trade["reason"] == "end":
                continue
            day = to_et(trade["entry_time"]).date()
            first = day if first is None or day < first else first
            last = day if last is None or day > last else last
        by_symbol[symbol] = _stats(symbol_trades)
        trades.extend(symbol_trades)
    summary = _stats(trades)
    summary["by_symbol"] = by_symbol
    summary["first_entry"] = first.isoformat() if first else None
    summary["last_entry"] = last.isoformat() if last else None
    return summary


# ── live loop ────────────────────────────────────────────────────────────


def _client(trigger):
    client = getattr(trigger, "data_client", None)
    if client is None:
        from signal_engine.data.alpaca_client import AlpacaDataClient

        client = AlpacaDataClient()
        trigger.data_client = client
    return client


def fetch_daily(trigger, symbols: list[str], start: datetime, end: datetime) -> dict:
    return _client(trigger).get_historical_bars(symbols, start, end, "1Day") or {}


def fetch_marks(trigger, symbols: list[str], start: datetime, end: datetime) -> dict:
    frames = _client(trigger).get_historical_bars(symbols, start, end, "5Min") or {}
    marks = {}
    for symbol, df in frames.items():
        if df is not None and not df.empty:
            marks[symbol] = float(df["close"].iloc[-1])
    return marks


def with_mark(df: pd.DataFrame, price: Optional[float], now) -> pd.DataFrame:
    """Use the latest trade as today's close so the 15:45 check sees the session."""
    if df is None or df.empty or price is None:
        return df
    out = df.copy()
    out.index = index_et(out.index)
    today = to_et(now).date()
    last = out.index[-1].date()
    if last == today:
        out.iloc[-1, out.columns.get_loc("close")] = price
        out.iloc[-1, out.columns.get_loc("high")] = max(float(out.iloc[-1]["high"]), price)
        out.iloc[-1, out.columns.get_loc("low")] = min(float(out.iloc[-1]["low"]), price)
        return out
    if last < today:
        row = out.iloc[-1].copy()
        row["open"] = row["high"] = row["low"] = row["close"] = price
        row["volume"] = 0
        extra = pd.DataFrame([row], index=pd.DatetimeIndex([pd.Timestamp(today, tz=ET)]))
        return pd.concat([out, extra])
    return out


def _held(trigger, symbol: str) -> bool:
    for trade in trigger.tracker.get_open_trades():
        if trade.get("ticker") == symbol and (trade.get("strategy") or "") == STRATEGY:
            return True
    return False


def _signal_row(df: pd.DataFrame, price: Optional[float], now, cfg: dict) -> Optional[pd.Series]:
    marked = with_mark(df, price, now)
    prepared = prepare(marked, cfg)
    if prepared.empty:
        return None
    row = prepared.iloc[-1]
    if to_et(prepared.index[-1]).date() != to_et(now).date():
        return None
    return row


def maybe_enter(trigger, now: datetime) -> list:
    """Buy at the close-window run. No-op outside 15:45-15:55 ET, and when the flag is off."""
    cfg = load_cfg(getattr(trigger, "pt_config", None))
    if not cfg["enabled"] or not in_entry_window(now, cfg):
        return []
    symbols = cfg["symbols"]
    slots = int(getattr(trigger, "max_positions", 10)) - len(trigger.tracker.get_open_trades())
    if slots <= 0 or not symbols:
        return []
    start = to_et(now) - pd.Timedelta(days=420)
    end = to_et(now).to_pydatetime()
    try:
        daily = fetch_daily(trigger, symbols, start.to_pydatetime(), end)
        marks = fetch_marks(trigger, symbols, (to_et(now) - pd.Timedelta(days=3)).to_pydatetime(), end)
    except Exception as exc:
        logger.warning("rsi2_pullback bars failed: %s", exc)
        return []

    gov = getattr(trigger, "governance", None)
    account = getattr(trigger, "_session_account", None)
    if account is None and gov is not None:
        snapshot = getattr(trigger, "_account_snapshot", None)
        account = snapshot() if snapshot else None
    try:
        weekend = weekend_submitted()
    except LaneBookError:
        logger.warning("skip_reason=weekly lane book unreadable")
        return []
    entered = []
    used = 0
    for symbol in symbols:
        if used >= slots:
            break
        if _held(trigger, symbol):
            logger.info("skip_reason=lane already holds ticker ticker=%s", symbol)
            continue
        if opposite_side_held(symbol, "long", trigger.tracker.get_open_trades(), weekend):
            logger.info("skip_reason=opposite side already open ticker=%s", symbol)
            continue
        frame = daily.get(symbol)
        if frame is None or getattr(frame, "empty", True):
            continue
        try:
            row = _signal_row(frame, marks.get(symbol), now, cfg)
        except Exception as exc:
            logger.warning("rsi2_pullback signal failed for %s: %s", symbol, exc)
            continue
        if row is None or pd.isna(row["rsi"]) or pd.isna(row["sma_trend"]):
            continue
        if float(row["rsi"]) >= cfg["rsi_entry_below"] or float(row["close"]) <= float(row["sma_trend"]):
            continue
        try:
            recorded = _submit(trigger, symbol, float(row["close"]), cfg, now, gov, account)
        except Exception as exc:
            logger.warning("rsi2_pullback entry failed for %s: %s", symbol, exc)
            continue
        if recorded is None:
            continue
        used += 1
        if not recorded.get("pending"):
            entered.append(recorded)
    return entered


def _submit(trigger, symbol, price, cfg, now, gov, account) -> Optional[dict]:
    if price <= 0:
        return None
    trade_size = cfg["trade_size"]
    day = to_et(now).strftime("%Y%m%d")
    cid = rsi2_entry_id(day, symbol)
    existing = trigger._existing_order(cid) if hasattr(trigger, "_existing_order") else None
    if existing:
        logger.info("skip_reason=duplicate client_order_id ticker=%s", symbol)
        return None
    if gov is not None:
        allowed, reason = gov.gate(STRATEGY, trade_size, account, now)
        if not allowed:
            logger.info("skip_reason=%s ticker=%s", reason, symbol)
            return None
    order = place_order(
        trigger.broker,
        lambda cid, ticker=symbol: trigger.broker.submit_market_buy(
            ticker, notional=trade_size, client_order_id=cid,
        ),
        cid,
    )
    entry_price = require_fill_price(order)
    if entry_price is None and order_is_dead(order):
        logger.warning("skip_reason=entry order ended without a fill ticker=%s", symbol)
        return None
    breakdown = {"strategy": STRATEGY, "stop_pct": cfg["stop_pct"], "mark": price}
    if entry_price is None or order_is_filling(order):
        trigger.tracker.log_entry(
            ticker=symbol, signal_date=now, entry_date=now, entry_price=None,
            qty=float(order.get("qty") or 0), notional=trade_size, recommendation="BUY",
            composite_score=0.0, signal_breakdown=breakdown, hold_period="swing",
            trade_id=order.get("id"), strategy=STRATEGY,
            client_order_id=order.get("client_order_id") or cid,
        )
        reserve = getattr(trigger, "_reserve_buying_power", None)
        if reserve:
            reserve(account, trade_size, order)
        return {"pending": True}
    qty = share_qty(order, trade_size) or (trade_size / entry_price)
    trade_id = trigger.tracker.log_entry(
        ticker=symbol, signal_date=now, entry_date=now, entry_price=entry_price,
        qty=float(qty), notional=round(float(qty) * entry_price, 2), recommendation="BUY",
        composite_score=0.0, signal_breakdown=breakdown, hold_period="swing",
        trade_id=order.get("id"), strategy=STRATEGY, client_order_id=cid,
    )
    reserve = getattr(trigger, "_reserve_buying_power", None)
    if reserve:
        reserve(account, trade_size, order)
    return {"ticker": symbol, "trade_id": trade_id, "score": 0.0, "side": "BUY"}


def manage_open_positions(trigger, now: datetime) -> list:
    """Stop any time. The average and the five-day limit are checked in the close window."""
    cfg = load_cfg(getattr(trigger, "pt_config", None))
    trades = [
        trade for trade in trigger.tracker.get_open_trades()
        if (trade.get("strategy") or "") == STRATEGY and trade.get("entry_price")
    ]
    if not trades:
        return []
    symbols = sorted({trade["ticker"] for trade in trades})
    start = to_et(now) - pd.Timedelta(days=30)
    end = to_et(now).to_pydatetime()
    daily, marks = {}, {}
    try:
        daily = fetch_daily(trigger, symbols, (to_et(now) - pd.Timedelta(days=420)).to_pydatetime(), end)
        marks = fetch_marks(trigger, symbols, start.to_pydatetime(), end)
    except Exception as exc:
        logger.warning("rsi2_pullback exit bars failed: %s", exc)
    closed = []
    for trade in trades:
        reason = None
        if daily or marks:
            reason = _exit_reason(trade, daily.get(trade["ticker"]), marks.get(trade["ticker"]), now, cfg)
        if reason is None and _exit_started(trigger, trade):
            reason = "resume"
        if reason is None:
            continue
        result = _close(trigger, trade, now, reason)
        if result:
            closed.append(result)
    return closed


def _exit_ids(trade_id: str):
    base = rsi2_exit_id(str(trade_id))
    yield base
    for n in range(2, 9):
        yield client_order_id(base, str(n))


def _exit_started(trigger, trade: dict) -> bool:
    """True when a closing order for this trade is already at the broker."""
    getter = getattr(trigger.broker, "get_order_by_client_id", None)
    if getter is None:
        return False
    for cid in _exit_ids(trade["trade_id"]):
        try:
            order = getter(cid)
        except Exception as exc:
            logger.warning("rsi2_pullback exit lookup failed for %s: %s", trade.get("ticker"), exc)
            return True
        if isinstance(order, dict):
            return True
    return False


def _exit_reason(trade: dict, df: Optional[pd.DataFrame], price: Optional[float], now, cfg: dict) -> Optional[str]:
    entry = float(trade["entry_price"])
    stop = _stop_price(entry, cfg)
    entry_day = to_et(trade["entry_date"]).date()
    today = to_et(now).date()
    if price is not None and price <= stop:
        return "stop"
    if df is not None and not df.empty and today > entry_day:
        frame = df.copy()
        frame.index = index_et(frame.index)
        todays = frame.loc[frame.index.date == today]
        if not todays.empty and float(todays["low"].min()) <= stop:
            return "stop"
    if not in_entry_window(now, cfg) or df is None or df.empty:
        return None
    prepared = prepare(with_mark(df, price, now), cfg)
    if prepared.empty or to_et(prepared.index[-1]).date() != today:
        return None
    held = _sessions_held(prepared.index, entry_day, today)
    row = prepared.iloc[-1]
    if held >= 1 and pd.notna(row["sma_exit"]) and float(row["close"]) > float(row["sma_exit"]):
        return "sma"
    if held >= cfg["max_hold_trading_days"]:
        return "time"
    return None


def _close(trigger, trade: dict, now: datetime, reason: str) -> Optional[dict]:
    qty = float(trade.get("qty") or 0)
    if qty <= 0 or not trade.get("entry_price"):
        logger.warning("skip_reason=no lane qty to close ticker=%s", trade.get("ticker"))
        return None
    entry = final_entry(trigger.broker, trade.get("trade_id"), qty, float(trade["entry_price"]))
    if entry is None:
        logger.warning("skip_reason=entry still filling ticker=%s", trade.get("ticker"))
        return None
    if entry != (qty, float(trade["entry_price"])):
        qty = entry[0]
        trigger.tracker.update_fill(trade["trade_id"], entry[1], qty, round(qty * entry[1], 2))
        trade = {**trade, "qty": qty, "entry_price": entry[1]}

    def send(cid, left, trade=trade):
        return trigger.broker.close_opened_qty(
            trade["ticker"], left, "long", client_order_id=cid,
        )

    exit_price = close_fully(
        trigger.broker,
        send,
        rsi2_exit_id(str(trade["trade_id"])),
        qty,
    )
    if exit_price is None:
        logger.warning("skip_reason=exit not finished ticker=%s", trade.get("ticker"))
        return None
    outcome = trigger.tracker.log_exit(trade["trade_id"], now, exit_price, notes=f"auto-exit: {reason}")
    gov = getattr(trigger, "governance", None)
    if gov is not None:
        gov.evaluate_pause(STRATEGY, now)
    return {"ticker": trade["ticker"], "trade_id": trade["trade_id"], "outcome_pct": outcome}
