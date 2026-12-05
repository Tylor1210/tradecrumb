"""Weekday VWAP / EMA pullback day trades.

5-minute bars. Session VWAP is the running sum of typical price times volume
from 09:30 ET, recomputed here from the bar OHLC and volume. EMA9 and EMA20
are on the 5-minute closes.

Long: close above VWAP and EMA9 above EMA20, then a bar whose low touches or
comes within the tolerance of EMA9, EMA20, or VWAP without closing below VWAP.
Enter on the first bar that closes back above EMA9. Stop just below the
pullback low or VWAP, whichever is lower. Target is 2R. Short is the mirror.
No entries before 09:45 ET or after 15:00 ET. Open positions flatten at 15:45 ET.

Paper only. Orders go through the same broker the live loop already uses.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from signal_engine.paper_trading.orders import (
    order_is_dead,
    place_order,
    require_fill_price,
    share_qty,
    vwap_entry_id,
    vwap_exit_id,
)

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
STRATEGY = "vwap_ema_pullback"

# The live job runs every 15 minutes, so a signal bar can be a few minutes old.
LOOKBACK_MINUTES = 20

DEFAULTS = {
    "enabled": False,
    "trade_size": 1000.0,
    "pullback_tolerance_pct": 0.1,
    "target_r": 2.0,
    "stop_buffer_pct": 0.05,
    "entry_after_et": "09:45",
    "entry_before_et": "15:00",
    "flatten_et": "15:45",
}


def load_cfg(pt_config: Optional[dict]) -> dict:
    cfg = dict(DEFAULTS)
    raw = (pt_config or {}).get(STRATEGY) or {}
    for key, value in raw.items():
        if value is not None:
            cfg[key] = value
    cfg["enabled"] = bool(cfg["enabled"])
    cfg["trade_size"] = float(cfg["trade_size"])
    cfg["pullback_tolerance_pct"] = float(cfg["pullback_tolerance_pct"])
    cfg["target_r"] = float(cfg["target_r"])
    cfg["stop_buffer_pct"] = float(cfg["stop_buffer_pct"])
    return cfg


def universe(wl_config: Optional[dict]) -> list[str]:
    """SPY, QQQ, then every public watchlist name, without duplicates."""
    symbols = ["SPY", "QQQ"]
    for ticker in (wl_config or {}).get("tickers") or []:
        if not ticker.get("public", True):
            continue
        symbol = str(ticker.get("symbol") or "").upper()
        if symbol and symbol not in symbols:
            symbols.append(symbol)
    return symbols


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


def _minutes(ts) -> int:
    et = to_et(ts)
    return et.hour * 60 + et.minute


def _hhmm(text: str) -> int:
    hour, minute = (int(part) for part in str(text).split(":"))
    return hour * 60 + minute


def in_entry_window(ts, cfg: dict) -> bool:
    et = to_et(ts)
    if et.weekday() >= 5:
        return False
    minute = et.hour * 60 + et.minute
    return _hhmm(cfg["entry_after_et"]) <= minute <= _hhmm(cfg["entry_before_et"])


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """VWAP restarted each regular session. Ignores any precomputed vwap column."""
    typical = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
    volume = df["volume"].astype(float)
    et = index_et(df.index)
    day = pd.Series(et.date, index=df.index)
    cum_pv = (typical * volume).groupby(day).cumsum()
    cum_v = volume.groupby(day).cumsum()
    return cum_pv / cum_v.replace(0, pd.NA)


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """Bars from 09:30 ET up to, but not including, 16:00 ET, weekdays only."""
    if df is None or df.empty:
        return df.iloc[0:0] if df is not None else pd.DataFrame()
    et = index_et(df.index)
    minute = et.hour * 60 + et.minute
    keep = (et.weekday < 5) & (minute >= 9 * 60 + 30) & (minute < 16 * 60)
    out = df.loc[keep].copy()
    out.index = et[keep]
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    bars = regular_session(df)
    if bars.empty:
        return bars
    out = bars.copy()
    out["ema9"] = ema(out["close"].astype(float), 9)
    out["ema20"] = ema(out["close"].astype(float), 20)
    out["vwap"] = session_vwap(out)
    return out


@dataclass
class _State:
    side: Optional[str] = None
    extreme: Optional[float] = None


@dataclass
class _Bar:
    ts: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    ema9: float
    ema20: float
    vwap: float


def _f(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _view(ts, row) -> _Bar:
    return _Bar(
        ts=to_et(ts),
        open=_f(row["open"]),
        high=_f(row["high"]),
        low=_f(row["low"]),
        close=_f(row["close"]),
        ema9=_f(row["ema9"]),
        ema20=_f(row["ema20"]),
        vwap=_f(row["vwap"]),
    )


def _levels(bar: _Bar) -> tuple[float, float, float]:
    return (bar.ema9, bar.ema20, bar.vwap)


def _touched_from_above(low: float, levels: tuple[float, ...], tol: float) -> bool:
    return any(level > 0 and low <= level * (1.0 + tol) for level in levels)


def _touched_from_below(high: float, levels: tuple[float, ...], tol: float) -> bool:
    return any(level > 0 and high >= level * (1.0 - tol) for level in levels)


def _ready(bar: _Bar) -> bool:
    return pd.notna(bar.ema9) and pd.notna(bar.ema20) and pd.notna(bar.vwap) and pd.notna(bar.close)


def step(state: _State, bar: _Bar, cfg: dict) -> tuple[_State, Optional[dict]]:
    """Advance one bar. Returns the next pullback state and an entry, if one fired."""
    if not _ready(bar):
        return state, None
    tol = cfg["pullback_tolerance_pct"] / 100.0
    buf = cfg["stop_buffer_pct"] / 100.0
    target_r = cfg["target_r"]
    levels = _levels(bar)
    window = in_entry_window(bar.ts, cfg)
    long_trend = bar.close > bar.vwap and bar.ema9 > bar.ema20
    short_trend = bar.close < bar.vwap and bar.ema9 < bar.ema20

    def long_entry(extreme: float) -> tuple[_State, Optional[dict]]:
        stop = min(extreme, bar.vwap) * (1.0 - buf)
        risk = bar.close - stop
        if risk <= 0:
            return _State(), None
        return _State(), {
            "side": "long",
            "time": bar.ts,
            "entry": bar.close,
            "stop": stop,
            "target": bar.close + target_r * risk,
            "pullback": extreme,
            "vwap": bar.vwap,
            "ema9": bar.ema9,
            "ema20": bar.ema20,
        }

    def short_entry(extreme: float) -> tuple[_State, Optional[dict]]:
        stop = max(extreme, bar.vwap) * (1.0 + buf)
        risk = stop - bar.close
        if risk <= 0:
            return _State(), None
        return _State(), {
            "side": "short",
            "time": bar.ts,
            "entry": bar.close,
            "stop": stop,
            "target": bar.close - target_r * risk,
            "pullback": extreme,
            "vwap": bar.vwap,
            "ema9": bar.ema9,
            "ema20": bar.ema20,
        }

    if state.side == "long":
        if bar.close < bar.vwap or bar.ema9 <= bar.ema20:
            state = _State()
        else:
            extreme = min(state.extreme, bar.low)
            if bar.close > bar.ema9 and bar.close > bar.vwap and window:
                return long_entry(extreme)
            return _State("long", extreme), None

    if state.side == "short":
        if bar.close > bar.vwap or bar.ema9 >= bar.ema20:
            state = _State()
        else:
            extreme = max(state.extreme, bar.high)
            if bar.close < bar.ema9 and bar.close < bar.vwap and window:
                return short_entry(extreme)
            return _State("short", extreme), None

    if long_trend and bar.close >= bar.vwap and _touched_from_above(bar.low, levels, tol):
        if bar.close > bar.ema9 and window:
            return long_entry(bar.low)
        return _State("long", bar.low), None

    if short_trend and bar.close <= bar.vwap and _touched_from_below(bar.high, levels, tol):
        if bar.close < bar.ema9 and window:
            return short_entry(bar.high)
        return _State("short", bar.high), None

    return state, None


def _session_changed(previous, current) -> bool:
    return previous is not None and to_et(previous).date() != to_et(current).date()


def iter_signals(prepared: pd.DataFrame, cfg: dict) -> list[dict]:
    state = _State()
    found = []
    previous = None
    if prepared is None or prepared.empty:
        return found
    for ts, row in prepared.iterrows():
        # A pullback that was still open at the prior close does not carry overnight.
        if _session_changed(previous, ts):
            state = _State()
        previous = ts
        state, signal = step(state, _view(ts, row), cfg)
        if signal is not None:
            found.append(signal)
            state = _State()
    return found


def _recent(signals: list[dict], now, lookback_minutes: int = LOOKBACK_MINUTES) -> Optional[dict]:
    if not signals:
        return None
    now_et = to_et(now)
    cutoff = now_et - pd.Timedelta(minutes=lookback_minutes)
    recent = [
        signal for signal in signals
        if signal["time"] >= cutoff and signal["time"] <= now_et and signal["time"].date() == now_et.date()
    ]
    return recent[-1] if recent else None


def signals_for(df: pd.DataFrame, cfg: dict, now) -> Optional[dict]:
    return _recent(iter_signals(prepare(df), cfg), now)


def _exit_price(side: str, bar: _Bar, stop: float, target: float, cfg: dict) -> tuple[Optional[float], Optional[str]]:
    flatten = _minutes(bar.ts) >= _hhmm(cfg["flatten_et"])
    if side == "long":
        if bar.open <= stop:
            return bar.open, "stop"
        if bar.low <= stop and bar.high >= target:
            if bar.open >= target:
                return bar.open, "target"
            return stop, "stop"
        if bar.low <= stop:
            return stop, "stop"
        if bar.high >= target:
            return (bar.open if bar.open >= target else target), "target"
        if flatten:
            return bar.close, "flatten"
        return None, None
    if bar.open >= stop:
        return bar.open, "stop"
    if bar.high >= stop and bar.low <= target:
        if bar.open <= target:
            return bar.open, "target"
        return stop, "stop"
    if bar.high >= stop:
        return stop, "stop"
    if bar.low <= target:
        return (bar.open if bar.open <= target else target), "target"
    if flatten:
        return bar.close, "flatten"
    return None, None


def _dollar_pnl(side: str, entry: float, exit_price: float, trade_size: float) -> float:
    if entry <= 0:
        return 0.0
    if side == "long":
        return trade_size * (exit_price - entry) / entry
    qty = int(trade_size // entry)
    if qty < 1:
        return 0.0
    return qty * (entry - exit_price)


def _record(position: dict, exit_time, exit_price: float, reason: str, trade_size: float) -> dict:
    return {
        "side": position["side"],
        "entry_time": position["time"],
        "exit_time": to_et(exit_time),
        "entry": position["entry"],
        "exit": exit_price,
        "reason": reason,
        "pnl": round(_dollar_pnl(position["side"], position["entry"], exit_price, trade_size), 2),
    }


def simulate(prepared: pd.DataFrame, cfg: dict, trade_size: float = 1000.0) -> list[dict]:
    """Event replay. One position at a time. Stop is checked before the target on a bar that hits both."""
    state = _State()
    position = None
    trades = []
    previous = None
    previous_close = None
    if prepared is None or prepared.empty:
        return trades
    for ts, row in prepared.iterrows():
        bar = _view(ts, row)
        if _session_changed(previous, bar.ts):
            if position is not None:
                trades.append(_record(position, previous, previous_close, "flatten", trade_size))
                position = None
            state = _State()
        if position is not None:
            exit_price, reason = _exit_price(position["side"], bar, position["stop"], position["target"], cfg)
            if exit_price is not None:
                trades.append(_record(position, bar.ts, exit_price, reason, trade_size))
                position = None
                state = _State()
            previous, previous_close = bar.ts, bar.close
            continue
        state, signal = step(state, bar, cfg)
        previous, previous_close = bar.ts, bar.close
        if signal is None:
            continue
        if signal["side"] == "short" and int(trade_size // signal["entry"]) < 1:
            state = _State()
            continue
        position = signal
        state = _State()
    if position is not None and previous is not None:
        trades.append(_record(position, previous, previous_close, "flatten", trade_size))
    return trades


def _session_dates(index) -> list:
    return list(dict.fromkeys(index_et(index).date))


def last_sessions(prepared: pd.DataFrame, sessions: int) -> pd.DataFrame:
    days = _session_dates(prepared.index)
    if not days:
        return prepared
    cutoff = days[-sessions] if len(days) > sessions else days[0]
    et = index_et(prepared.index)
    return prepared.loc[pd.Series(et.date, index=prepared.index) >= cutoff]


def run_backtest(frames: dict, cfg: Optional[dict] = None, sessions: int = 60, trade_size: float = 1000.0) -> dict:
    """Replay the last `sessions` trading days. Indicators are warmed up on the bars before that window."""
    cfg = cfg or load_cfg({STRATEGY: {"enabled": True}})
    size = float(cfg.get("trade_size") or trade_size)
    by_symbol = {}
    trades = []
    session_count = 0
    for symbol, df in frames.items():
        prepared = prepare(df)
        if prepared.empty:
            by_symbol[symbol] = _stats([])
            continue
        days = _session_dates(prepared.index)
        session_count = max(session_count, min(sessions, len(days)))
        window = last_sessions(prepared, sessions)
        symbol_trades = simulate(window, cfg, size)
        for trade in symbol_trades:
            trade["symbol"] = symbol
        by_symbol[symbol] = _stats(symbol_trades)
        trades.extend(symbol_trades)
    summary = _stats(trades)
    summary["sessions"] = session_count
    summary["by_symbol"] = by_symbol
    return summary


def _stats(trades: list[dict]) -> dict:
    count = len(trades)
    wins = sum(1 for trade in trades if trade["pnl"] > 0)
    pnl = round(sum(trade["pnl"] for trade in trades), 2)
    return {
        "trade_count": count,
        "win_rate_pct": round(wins / count * 100.0, 2) if count else None,
        "pnl_dollars": pnl,
    }


# ── live loop ────────────────────────────────────────────────────────────


def fetch_bars(trigger, symbols: list[str], start: datetime, end: datetime) -> dict:
    client = getattr(trigger, "data_client", None)
    if client is None:
        from signal_engine.data.alpaca_client import AlpacaDataClient

        client = AlpacaDataClient()
        trigger.data_client = client
    return client.get_historical_bars(symbols, start, end, "5Min") or {}


def _breakdown(signal: dict) -> dict:
    return {
        "strategy": STRATEGY,
        "side": signal["side"],
        "stop": signal["stop"],
        "target": signal["target"],
        "pullback": signal["pullback"],
        "vwap": signal["vwap"],
        "ema9": signal["ema9"],
        "ema20": signal["ema20"],
        "bar_time": to_et(signal["time"]).isoformat(),
    }


def _open_count(trigger) -> int:
    return len(trigger.tracker.get_open_trades())


def _held_by_lane(trigger, symbol: str) -> bool:
    for trade in trigger.tracker.get_open_trades():
        if trade.get("ticker") == symbol and (trade.get("strategy") or "") == STRATEGY:
            return True
    return False


def maybe_enter(trigger, now: datetime) -> list:
    """Submit new paper entries. No-op when the flag is off or the clock is outside 09:45–15:00 ET."""
    cfg = load_cfg(getattr(trigger, "pt_config", None))
    if not cfg["enabled"] or not in_entry_window(now, cfg):
        return []
    symbols = universe(getattr(trigger, "wl_config", None))
    slots = int(getattr(trigger, "max_positions", 10)) - _open_count(trigger)
    if slots <= 0 or not symbols:
        return []
    start = to_et(now) - pd.Timedelta(days=10)
    try:
        frames = fetch_bars(trigger, symbols, start.to_pydatetime(), to_et(now).to_pydatetime())
    except Exception as exc:
        logger.warning("vwap_ema_pullback bars failed: %s", exc)
        return []

    gov = getattr(trigger, "governance", None)
    account = getattr(trigger, "_session_account", None)
    if account is None and gov is not None:
        snapshot = getattr(trigger, "_account_snapshot", None)
        account = snapshot() if snapshot else None
    entered = []
    used = 0
    for symbol in symbols:
        if used >= slots:
            break
        df = frames.get(symbol)
        if df is None or getattr(df, "empty", True):
            continue
        if _held_by_lane(trigger, symbol):
            logger.info("skip_reason=lane already holds ticker ticker=%s", symbol)
            continue
        try:
            signal = signals_for(df, cfg, now)
        except Exception as exc:
            logger.warning("vwap_ema_pullback signal failed for %s: %s", symbol, exc)
            continue
        if signal is None:
            continue
        try:
            row = _submit(trigger, symbol, signal, cfg, now, gov, account)
        except Exception as exc:
            logger.warning("vwap_ema_pullback entry failed for %s: %s", symbol, exc)
            continue
        if row is None:
            continue
        used += 1
        if not row.get("pending"):
            entered.append(row)
    return entered


def _submit(trigger, symbol, signal, cfg, now, gov, account) -> Optional[dict]:
    side = "BUY" if signal["side"] == "long" else "SHORT"
    price = float(signal["entry"])
    if price <= 0:
        return None
    trade_size = cfg["trade_size"]
    sized_qty = None
    if side == "SHORT":
        sized_qty = int(trade_size // price)
        if sized_qty < 1:
            logger.info(
                "skip_reason=trade size below one share ticker=%s price=%.2f", symbol, price,
            )
            return None
        order_notional = sized_qty * price
    else:
        order_notional = trade_size

    day = to_et(signal["time"]).strftime("%Y%m%d")
    stamp = to_et(signal["time"]).strftime("%H%M")
    cid = vwap_entry_id(day, symbol, side, stamp)
    existing = trigger._existing_order(cid) if hasattr(trigger, "_existing_order") else None
    if existing:
        logger.info("skip_reason=duplicate client_order_id ticker=%s", symbol)
        return None
    if gov is not None:
        allowed, reason = gov.gate(STRATEGY, order_notional, account, now)
        if not allowed:
            logger.info("skip_reason=%s ticker=%s", reason, symbol)
            return None

    if side == "BUY":
        order = place_order(
            trigger.broker,
            lambda cid, ticker=symbol: trigger.broker.submit_market_buy(
                ticker, notional=trade_size, client_order_id=cid,
            ),
            cid,
        )
    else:
        order = place_order(
            trigger.broker,
            lambda cid, ticker=symbol, qty=sized_qty: trigger.broker.submit_market_short(
                ticker, qty=qty, client_order_id=cid,
            ),
            cid,
        )
    entry_price = require_fill_price(order)
    if entry_price is None and order_is_dead(order):
        logger.warning("skip_reason=entry order ended without a fill ticker=%s", symbol)
        return None
    breakdown = _breakdown(signal)
    if entry_price is None:
        trigger.tracker.log_entry(
            ticker=symbol, signal_date=now, entry_date=now, entry_price=None,
            qty=float(order.get("qty") or 0), notional=order_notional, recommendation=side,
            composite_score=0.0, signal_breakdown=breakdown, hold_period="intraday",
            trade_id=order.get("id"), strategy=STRATEGY,
            client_order_id=order.get("client_order_id") or cid,
        )
        _reserve(trigger, account, order_notional, order)
        return {"pending": True}
    qty = share_qty(order, order_notional)
    if qty <= 0:
        qty = float(sized_qty or (trade_size / entry_price))
    trade_id = trigger.tracker.log_entry(
        ticker=symbol, signal_date=now, entry_date=now, entry_price=entry_price,
        qty=qty, notional=round(qty * entry_price, 2), recommendation=side,
        composite_score=0.0, signal_breakdown=breakdown, hold_period="intraday",
        trade_id=order.get("id"), strategy=STRATEGY, client_order_id=cid,
    )
    _reserve(trigger, account, order_notional, order)
    return {"ticker": symbol, "trade_id": trade_id, "score": 0.0, "side": side}


def _reserve(trigger, account, notional, order) -> None:
    reserve = getattr(trigger, "_reserve_buying_power", None)
    if reserve:
        reserve(account, notional, order)


def _info(trade: dict) -> dict:
    raw = trade.get("signal_breakdown_json") or trade.get("signal_breakdown") or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


def _hit(side: str, high: float, low: float, stop: float, target: float) -> Optional[str]:
    """Live check uses the bar range. A bar that reaches both exits as a stop."""
    if side == "short":
        if high >= stop:
            return "stop"
        if low <= target:
            return "target"
        return None
    if low <= stop:
        return "stop"
    if high >= target:
        return "target"
    return None


def manage_open_positions(trigger, now: datetime) -> list:
    """Close an open VWAP trade on its stop, its target, or the 15:45 ET bar."""
    cfg = load_cfg(getattr(trigger, "pt_config", None))
    trades = [
        trade for trade in trigger.tracker.get_open_trades()
        if (trade.get("strategy") or "") == STRATEGY and trade.get("entry_price")
    ]
    if not trades:
        return []
    start = to_et(now) - pd.Timedelta(days=2)
    try:
        frames = fetch_bars(
            trigger, sorted({trade["ticker"] for trade in trades}),
            start.to_pydatetime(), to_et(now).to_pydatetime(),
        )
    except Exception as exc:
        logger.warning("vwap_ema_pullback exit bars failed: %s", exc)
        return []
    closed = []
    for trade in trades:
        reason = _exit_reason(trade, frames.get(trade["ticker"]), cfg)
        if reason is None:
            continue
        result = _close(trigger, trade, now, reason)
        if result:
            closed.append(result)
    return closed


def _exit_reason(trade: dict, df: Optional[pd.DataFrame], cfg: dict) -> Optional[str]:
    info = _info(trade)
    stop = info.get("stop")
    target = info.get("target")
    if stop is None or target is None or df is None or df.empty:
        return None
    side = "short" if trade.get("recommendation") == "SHORT" else "long"
    cutoff = _parse_ts(info.get("bar_time")) or _parse_ts(trade.get("entry_date"))
    frame = df.copy()
    frame.index = index_et(df.index)
    for ts, row in frame.iterrows():
        if cutoff is not None and ts <= cutoff:
            continue
        reason = _hit(side, _f(row.get("high")), _f(row.get("low")), float(stop), float(target))
        if reason:
            return reason
        if _minutes(ts) >= _hhmm(cfg["flatten_et"]):
            return "flatten"
    return None


def _parse_ts(value) -> Optional[pd.Timestamp]:
    if not value:
        return None
    try:
        return to_et(value)
    except (TypeError, ValueError):
        return None


def _close(trigger, trade: dict, now: datetime, reason: str) -> Optional[dict]:
    qty = float(trade.get("qty") or 0)
    if qty <= 0 or not trade.get("entry_price"):
        logger.warning("skip_reason=no lane qty to close ticker=%s", trade.get("ticker"))
        return None
    direction = "short" if trade.get("recommendation") == "SHORT" else "long"
    order = place_order(
        trigger.broker,
        lambda cid, trade=trade, qty=qty, direction=direction: trigger.broker.close_opened_qty(
            trade["ticker"], qty, direction, client_order_id=cid,
        ),
        vwap_exit_id(str(trade["trade_id"])),
    )
    exit_price = require_fill_price(order)
    if exit_price is None:
        logger.warning("skip_reason=no fill price on exit ticker=%s", trade.get("ticker"))
        return None
    outcome = trigger.tracker.log_exit(
        trade["trade_id"], now, exit_price, notes=f"auto-exit: {reason}",
    )
    gov = getattr(trigger, "governance", None)
    if gov is not None:
        gov.evaluate_pause(STRATEGY, now)
    return {"ticker": trade["ticker"], "trade_id": trade["trade_id"], "outcome_pct": outcome}
