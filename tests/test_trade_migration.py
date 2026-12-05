"""Existing paper-trade databases gain a strategy column and dollar P&L."""

import sqlite3
from datetime import datetime

from signal_engine.paper_trading.tracker import TradeTracker


_OLD_SQL = """
CREATE TABLE trades (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id              TEXT UNIQUE NOT NULL,
    ticker                TEXT NOT NULL,
    signal_date           TEXT NOT NULL,
    entry_date            TEXT,
    entry_price           REAL,
    exit_date             TEXT,
    exit_price            REAL,
    qty                   REAL,
    notional              REAL,
    outcome_pct           REAL,
    status                TEXT DEFAULT 'OPEN',
    recommendation        TEXT,
    composite_score       REAL,
    hold_period           TEXT,
    signal_breakdown_json TEXT,
    notes                 TEXT,
    created_at            TEXT DEFAULT CURRENT_TIMESTAMP
)
"""


def test_old_db_defaults_strategy_and_backfills_dollar_pnl(tmp_path):
    path = tmp_path / "paper.db"
    with sqlite3.connect(path) as conn:
        conn.execute(_OLD_SQL)
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, ticker, signal_date, entry_price, qty, notional,
                outcome_pct, recommendation, status
            ) VALUES ('long-1', 'AAPL', '2026-01-01', 100, 10, 1000, -5, 'BUY', 'CLOSED')
            """
        )
        conn.execute(
            """
            INSERT INTO trades (
                trade_id, ticker, signal_date, entry_price, qty, notional,
                outcome_pct, recommendation, status
            ) VALUES ('short-1', 'XYZ', '2026-01-01', 50, 4, 999, 10, 'SHORT', 'CLOSED')
            """
        )

    tracker = TradeTracker(path)
    long_row = tracker.get_trade("long-1")
    short_row = tracker.get_trade("short-1")

    assert long_row["strategy"] == "composite_day"
    assert long_row["pnl_dollars"] == -50.0  # 1000 * -5%
    # Shorts use qty * price, not the stale notional of 999.
    assert short_row["strategy"] == "composite_day"
    assert short_row["pnl_dollars"] == 20.0  # 4 * 50 * 10%

    fresh = tracker.log_entry(
        ticker="MSFT", signal_date=datetime.now(), entry_date=datetime.now(),
        entry_price=100, qty=1, notional=100, recommendation="BUY", composite_score=0.5,
        signal_breakdown={},
    )
    assert tracker.get_trade(fresh)["strategy"] == "composite_day"
