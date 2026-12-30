"""
Live intraday day-trading trigger.

Each call to `run_once()` is one "tick": near the close it exits any open
intraday positions, otherwise it re-scans the watchlist and submits
fixed-notional paper day trades for anything crossing the execution
threshold that isn't already held.

Intended to be invoked repeatedly during market hours — either as a
foreground poll loop (`signal-engine live`) or as a single tick from cron
(`signal-engine live --once`). Only ever touches the Alpaca *paper* endpoint
via PaperTradingBroker.
"""

import logging
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from signal_engine.paper_trading.lanes import LaneBookError, opposite_side_held, weekend_submitted
from signal_engine.paper_trading.orders import (
    close_fully,
    composite_entry_id,
    composite_exit_id,
    final_entry,
    order_is_dead,
    order_is_filling,
    place_order,
    require_fill_price,
    share_qty,
)

logger = logging.getLogger(__name__)

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN = (9, 30)
MARKET_CLOSE = (16, 0)
EXIT_CUTOFF = (15, 45)  # start closing intraday positions 15 min before the close


def _at(now: datetime, hour: int, minute: int) -> datetime:
    return now.replace(hour=hour, minute=minute, second=0, microsecond=0)


def is_market_hours(now: Optional[datetime] = None) -> bool:
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    if now.weekday() >= 5:
        return False
    return _at(now, *MARKET_OPEN) <= now <= _at(now, *MARKET_CLOSE)


def is_near_close(now: Optional[datetime] = None) -> bool:
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    return _at(now, *EXIT_CUTOFF) <= now <= _at(now, *MARKET_CLOSE)


def _report_to_dict(report) -> dict:
    d = asdict(report)
    d["date"] = report.date.isoformat() if isinstance(report.date, datetime) else str(report.date)
    return d


class LiveDayTradeTrigger:
    """Signal-driven, fixed-notional paper day trading."""

    # WHY retry here: only the 15:45 run closes day trades, so a close left for
    # "next time" would be held overnight. Nothing is sent after 16:00, because
    # that order would wait for the next open. Retries stop a little earlier.
    EXIT_LIMIT_SEC = 600
    EXIT_MARGIN_SEC = 20
    EXIT_RETRY_SEC = 15

    def __init__(self, pt_config: dict, sig_config: dict, wl_config: dict):
        from signal_engine.paper_trading.broker import PaperTradingBroker
        from signal_engine.paper_trading.tracker import TradeTracker

        self.pt_config = pt_config
        self.sig_config = sig_config
        self.wl_config = wl_config
        self.trade_size = float(pt_config.get("fixed_trade_size") or 1000.0)
        self.execution_threshold = float(pt_config.get("execution_threshold", 0.55))
        self.max_positions = int(pt_config.get("max_positions", 10))
        self.tracker = TradeTracker()
        self.broker = PaperTradingBroker()
        from signal_engine.paper_trading.governance import build_governance

        self.governance = build_governance(pt_config.get("budget"))

    # ── Signal computation ───────────────────────────────────────────────

    def _compute_signals(self, scan_date: datetime) -> list:
        import os

        from signal_engine.data.alpaca_client import AlpacaDataClient
        from signal_engine.data.cache import ParquetCache
        from signal_engine.data.news_client import FinnhubNewsClient, NewsAPIClient
        from signal_engine.signals.composite import CompositeScorer
        from signal_engine.signals.political import PoliticalTriggerDetector
        from signal_engine.signals.patterns import PatternDetector
        from signal_engine.signals.sentiment import SentimentAnalyzer
        from signal_engine.signals.technical import TechnicalAnalyzer

        watchlist = self.wl_config.get("tickers", [])
        public_tickers = [t for t in watchlist if t.get("public", True)]
        symbols = [t["symbol"] for t in public_tickers]
        if not symbols:
            return [], {}

        alpaca = AlpacaDataClient()
        cache = ParquetCache()
        finnhub = FinnhubNewsClient() if os.getenv("FINNHUB_API_KEY") else None
        newsapi = NewsAPIClient() if os.getenv("NEWSAPI_KEY") else None

        price_start = scan_date - timedelta(days=400)
        cache_key = cache.cache_key_for_bars(symbols, price_start, scan_date, "1Day")
        price_data = cache.get(cache_key, ttl_hours=1)  # short TTL — intraday wants fresh bars
        if not isinstance(price_data, dict):
            price_data = alpaca.get_historical_bars(symbols, price_start, scan_date)

        from_date_str = (scan_date - timedelta(days=3)).strftime("%Y-%m-%d")
        to_date_str = scan_date.strftime("%Y-%m-%d")
        all_news = []
        if finnhub:
            for sym in symbols[:15]:  # rate limit protection
                try:
                    all_news.extend(finnhub.get_company_news(sym, from_date_str, to_date_str))
                except Exception:
                    pass
            try:
                all_news.extend(finnhub.get_market_news("general"))
            except Exception:
                pass
        if newsapi:
            flat_kws = [
                kw
                for kws in self.sig_config.get("political", {}).get("political_keywords", {}).values()
                for kw in kws
            ]
            try:
                all_news.extend(newsapi.search_political_news(flat_kws[:6], from_date_str, to_date_str))
            except Exception:
                pass

        tech_analyzer = TechnicalAnalyzer(self.sig_config.get("technical", {}))
        sent_analyzer = SentimentAnalyzer(self.sig_config.get("sentiment", {}))
        watchlist_map = {t["symbol"]: t for t in watchlist}
        pol_detector = PoliticalTriggerDetector(self.sig_config.get("political", {}), watchlist_map)
        pattern_detector = PatternDetector(self.sig_config.get("pattern", {}))
        weights = self.sig_config.get(
            "weights", {"technical": 0.30, "sentiment": 0.25, "political": 0.15, "pattern": 0.30}
        )
        thresholds = self.sig_config.get("thresholds", {"buy_signal": 0.55, "sell_signal": -0.40})
        scorer = CompositeScorer(weights, thresholds)

        reports = []
        last_prices = {}
        for ticker in symbols:
            df = price_data.get(ticker)
            if df is None or df.empty:
                continue
            technical = tech_analyzer.compute(ticker, df)
            sentiment = sent_analyzer.compute(ticker, all_news, scan_date)
            political = pol_detector.compute(ticker, all_news, scan_date)
            pattern = pattern_detector.compute(ticker, df)
            reports.append(scorer.compute(ticker, technical, sentiment, political, pattern))
            last_prices[ticker] = float(df["close"].iloc[-1])
        return reports, last_prices

    # ── Exit ──────────────────────────────────────────────────────────────

    def exit_intraday_positions(self, now: datetime) -> list:
        closed, waiting = [], self.tracker.get_open_trades()
        begun = time.monotonic()
        until_close = (_at(now, *MARKET_CLOSE) - now).total_seconds()
        last_retry = begun + min(self.EXIT_LIMIT_SEC, until_close - self.EXIT_MARGIN_SEC)
        closes_at = deadline = begun + until_close
        while True:
            done, waiting = self._exit_round(waiting, now, deadline, closes_at)
            closed += done
            if not waiting or time.monotonic() + self.EXIT_RETRY_SEC >= last_retry:
                break
            time.sleep(self.EXIT_RETRY_SEC)
            deadline = last_retry
        for trade in waiting:
            logger.error("day trade NOT closed, still open: %s", trade["ticker"])
        return closed

    def _exit_round(self, trades: list, now: datetime, deadline: float, closes_at: float) -> tuple:
        """Try to close each trade once, starting none after `deadline`. Returns the closed ones and those worth trying again."""
        closed, waiting = [], []
        for trade in trades:
            if trade.get("hold_period") != "intraday":
                continue
            qty = float(trade.get("qty") or 0)
            if qty <= 0:
                logger.warning("skip_reason=no lane qty to close ticker=%s", trade["ticker"])
                continue
            if time.monotonic() >= deadline:
                waiting.append(trade)
                continue
            direction = "short" if trade.get("recommendation") == "SHORT" else "long"
            try:
                if not trade.get("entry_price"):
                    logger.warning("skip_reason=entry fill not recorded ticker=%s", trade["ticker"])
                    continue
                # A day trade's id is its opening order's id.
                entry = final_entry(self.broker, trade["trade_id"], qty, float(trade["entry_price"]))
                if entry is None:
                    logger.warning("skip_reason=entry still filling ticker=%s", trade["ticker"])
                    waiting.append(trade)
                    continue
                if entry != (qty, float(trade["entry_price"])):
                    qty = entry[0]
                    self.tracker.update_fill(trade["trade_id"], entry[1], qty, round(qty * entry[1], 2))
                    trade = {**trade, "qty": qty, "entry_price": entry[1]}      # a retry starts from the corrected count

                def send(cid, left, trade=trade, direction=direction):
                    # Checked per order: the lookups before it can be slow.
                    if time.monotonic() >= closes_at:
                        raise RuntimeError("market closed before the closing order was sent")
                    return self.broker.close_opened_qty(trade["ticker"], left, direction, client_order_id=cid)

                exit_price = close_fully(
                    self.broker,
                    send,
                    composite_exit_id(trade["trade_id"]),
                    qty,
                )
                if exit_price is None:
                    logger.warning("skip_reason=exit not finished ticker=%s", trade["ticker"])
                    waiting.append(trade)
                    continue
                outcome = self.tracker.log_exit(
                    trade["trade_id"], now, exit_price, notes="auto-exit: intraday close"
                )
                closed.append({"ticker": trade["ticker"], "trade_id": trade["trade_id"], "outcome_pct": outcome})
                gov = getattr(self, "governance", None)
                if gov is not None:
                    gov.evaluate_pause(trade.get("strategy") or "composite_day", now)
            except Exception as e:
                logger.warning("Exit failed for %s: %s", trade["ticker"], e)
                waiting.append(trade)
        return closed, waiting

    # ── Entry ─────────────────────────────────────────────────────────────

    def enter_new_trades(self, now: datetime) -> list:
        open_trades = self.tracker.get_open_trades()
        # Each lane skips only the names it already holds. A shared max_positions
        # still counts every open trade, so two lanes cannot blow past the cap.
        open_tickers = {
            t["ticker"] for t in open_trades
            if (t.get("strategy") or "composite_day") == "composite_day"
        }
        slots = self.max_positions - len(open_trades)
        if slots <= 0:
            return []

        reports, last_prices = self._compute_signals(now)
        try:
            weekend = weekend_submitted()
        except LaneBookError:
            logger.warning("skip_reason=weekly lane book unreadable")
            return []
        long_candidates = [
            r for r in reports
            if r.composite_score >= self.execution_threshold
            and r.ticker not in open_tickers
            and not opposite_side_held(r.ticker, "long", open_trades, weekend)
        ]
        short_candidates = [
            r for r in reports
            if r.composite_score <= -self.execution_threshold
            and r.ticker not in open_tickers
            and not opposite_side_held(r.ticker, "short", open_trades, weekend)
        ]
        long_candidates.sort(key=lambda r: r.composite_score, reverse=True)
        short_candidates.sort(key=lambda r: r.composite_score)

        # Interleave BUY/SHORT candidates so one direction can't starve the other of slots.
        candidates: list = []
        li = si = 0
        while len(candidates) < slots and (li < len(long_candidates) or si < len(short_candidates)):
            if li < len(long_candidates):
                candidates.append(("BUY", long_candidates[li]))
                li += 1
            if len(candidates) >= slots:
                break
            if si < len(short_candidates):
                candidates.append(("SHORT", short_candidates[si]))
                si += 1

        entered = []
        gov = getattr(self, "governance", None)
        account = self._account_snapshot() if gov is not None else None
        # A later pass in this tick, including the close-window RSI(2) check,
        # must see cash this pass already took.
        self._session_account = account
        session_day = self._session_day(now)
        for side, r in candidates:
            try:
                price = last_prices.get(r.ticker)
                if side == "SHORT":
                    if not price or price <= 0:
                        logger.warning("No reference price for %s, skipping short entry", r.ticker)
                        continue
                    sized_qty = int(self.trade_size // price)  # shorts require whole-share qty
                    if sized_qty < 1:
                        logger.info(
                            "Trade size $%.0f too small for 1 share of %s at $%.2f — skipping short",
                            self.trade_size, r.ticker, price,
                        )
                        continue
                    order_notional = sized_qty * price
                else:
                    sized_qty = None
                    order_notional = self.trade_size

                cid = composite_entry_id(session_day, r.ticker, side)
                existing = self._existing_order(cid)
                if existing:
                    logger.info("skip_reason=duplicate client_order_id ticker=%s", r.ticker)
                    continue
                if gov is not None:
                    allowed, reason = gov.gate("composite_day", order_notional, account, now)
                    if not allowed:
                        logger.info("skip_reason=%s ticker=%s", reason, r.ticker)
                        continue

                if side == "BUY":
                    order = place_order(
                        self.broker,
                        lambda cid, ticker=r.ticker: self.broker.submit_market_buy(
                            ticker, notional=self.trade_size, client_order_id=cid,
                        ),
                        cid,
                    )
                else:
                    order = place_order(
                        self.broker,
                        lambda cid, ticker=r.ticker, s_qty=sized_qty: self.broker.submit_market_short(
                            ticker, qty=s_qty, client_order_id=cid,
                        ),
                        cid,
                    )

                entry_price = require_fill_price(order)
                if entry_price is None and order_is_dead(order):
                    logger.warning("skip_reason=entry order ended without a fill ticker=%s", r.ticker)
                    continue
                if entry_price is None:
                    # The order is working. Remember it so the close can see it,
                    # and so the next poll records the fill instead of sending again.
                    self.tracker.log_entry(
                        ticker=r.ticker, signal_date=now, entry_date=now, entry_price=None,
                        qty=float(order.get("qty") or 0), notional=order_notional, recommendation=side,
                        composite_score=r.composite_score, signal_breakdown=_report_to_dict(r),
                        hold_period="intraday", trade_id=order.get("id"), strategy="composite_day",
                        client_order_id=order.get("client_order_id") or cid,
                    )
                    self._reserve_buying_power(account, order_notional, order)
                    continue
                qty = order.get("qty")
                if not qty:
                    qty = sized_qty if sized_qty else (self.trade_size / entry_price)
                qty = float(qty)
                trade_id = self.tracker.log_entry(
                    ticker=r.ticker,
                    signal_date=now,
                    entry_date=now,
                    entry_price=entry_price,
                    qty=qty,
                    notional=round(qty * entry_price, 2),
                    recommendation=side,
                    composite_score=r.composite_score,
                    signal_breakdown=_report_to_dict(r),
                    hold_period="intraday",
                    trade_id=order.get("id"),
                    strategy="composite_day",
                    client_order_id=cid,
                )
                entered.append({"ticker": r.ticker, "trade_id": trade_id, "score": r.composite_score, "side": side})
                self._reserve_buying_power(account, order_notional, order)
            except Exception as e:
                logger.warning("Entry failed for %s (%s): %s", r.ticker, side, e)
        return entered

    def _reserve_buying_power(self, account, notional, order) -> None:
        """Later orders in this pass see the cash the earlier ones already took."""
        if not account or not order or not order.get("newly_sent"):
            return
        try:
            account["buying_power"] = float(account["buying_power"]) - float(notional)
        except (KeyError, TypeError, ValueError):
            return

    def _session_day(self, now: datetime) -> str:
        if now.tzinfo is None:
            now = now.replace(tzinfo=MARKET_TZ)
        return now.astimezone(MARKET_TZ).strftime("%Y%m%d")

    def _existing_order(self, client_order_id: str):
        finder = getattr(self.tracker, "get_by_client_order_id", None)
        if finder is None:
            return None
        found = finder(client_order_id)
        return found if isinstance(found, dict) else None

    def _account_snapshot(self) -> Optional[dict]:
        try:
            return self.broker.get_account()
        except Exception as exc:
            logger.warning("account check failed: %s", exc)
            return None

    def _refresh_pending_entries(self) -> None:
        """Write the fill onto rows that were stored while the order was still working."""
        for trade in self.tracker.get_open_trades():
            if trade.get("entry_price"):
                continue
            cid = trade.get("client_order_id")
            if not cid:
                continue
            try:
                order = self.broker.get_order_by_client_id(cid)
            except Exception as exc:
                logger.warning("fill refresh failed for %s: %s", trade.get("ticker"), exc)
                continue
            if order_is_dead(order) and not require_fill_price(order):
                self.tracker.abandon_open(trade["trade_id"], "entry order ended without a fill")
                continue
            if order_is_filling(order):
                continue
            price = require_fill_price(order)
            qty = share_qty(order, trade.get("notional"))
            if not price or qty <= 0:
                continue
            self.tracker.update_fill(trade["trade_id"], price, qty, round(qty * price, 2))

    # ── One tick ──────────────────────────────────────────────────────────

    def run_once(self, force: bool = False) -> dict:
        now = datetime.now(MARKET_TZ)
        result: dict = {"timestamp": now.isoformat(), "entered": [], "exited": []}

        if not force and not is_market_hours(now):
            result["skipped"] = "outside market hours"
            return result

        self._session_account = None
        self._refresh_pending_entries()
        try:
            from signal_engine.strategies.rsi2_pullback import manage_open_positions

            result["exited"].extend(manage_open_positions(self, now))
        except Exception as exc:
            logger.warning("rsi2_pullback manage failed: %s", exc)
        # The 15:45 run can spend several minutes retrying day-trade closes.
        # RSI(2) entries and close-window exits have to run while 15:45-15:55 ET
        # is still open, so the entry check goes before that retry loop.
        if not force and is_near_close(now):
            try:
                from signal_engine.strategies.rsi2_pullback import maybe_enter

                result["entered"].extend(maybe_enter(self, now))
            except Exception as exc:
                logger.warning("rsi2_pullback entry pass failed: %s", exc)
            result["exited"].extend(self.exit_intraday_positions(datetime.now(MARKET_TZ)))
        else:
            result["entered"].extend(self.enter_new_trades(now))
            try:
                from signal_engine.strategies.rsi2_pullback import maybe_enter

                result["entered"].extend(maybe_enter(self, now))
            except Exception as exc:
                logger.warning("rsi2_pullback entry pass failed: %s", exc)

        return result
