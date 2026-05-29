from __future__ import annotations

import csv
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .models import Candle, MarketTick


def load_price_csv(path: str | Path, symbol: str) -> list[MarketTick]:
    """Load a CSV with at least timestamp and close columns."""
    ticks: list[MarketTick] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "close"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            ticks.append(
                MarketTick(
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    symbol=symbol,
                    close=float(row["close"]),
                )
            )

    return sorted(ticks, key=lambda tick: tick.timestamp)


def load_candle_csv(path: str | Path, symbol: str, timeframe: str = "1d") -> list[Candle]:
    """Load OHLCV candles from CSV; close-only files are upgraded to flat candles."""
    candles: list[Candle] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "close"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            close = float(row["close"])
            candles.append(
                Candle(
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    symbol=symbol,
                    timeframe=timeframe,
                    open=float(row.get("open") or close),
                    high=float(row.get("high") or close),
                    low=float(row.get("low") or close),
                    close=close,
                    volume=float(row.get("volume") or 0.0),
                )
            )

    return sorted(candles, key=lambda candle: candle.timestamp)


class CandleStore:
    def __init__(self, path: str | Path = "data/yasaf.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    timestamp TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (timestamp, exchange, symbol, timeframe)
                )
                """
            )
            conn.commit()

    def save_candles(self, exchange: str, candles: list[Candle]) -> int:
        with closing(self._connect()) as conn:
            before = conn.total_changes
            conn.executemany(
                """
                INSERT OR REPLACE INTO candles
                (timestamp, exchange, symbol, timeframe, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        candle.timestamp.isoformat(),
                        exchange,
                        candle.symbol,
                        candle.timeframe,
                        candle.open,
                        candle.high,
                        candle.low,
                        candle.close,
                        candle.volume,
                    )
                    for candle in candles
                ],
            )
            conn.commit()
            return conn.total_changes - before

    def load_candles(self, exchange: str, symbol: str, timeframe: str, limit: int | None = None) -> list[Candle]:
        query = """
            SELECT timestamp, symbol, timeframe, open, high, low, close, volume
            FROM candles
            WHERE exchange = ? AND symbol = ? AND timeframe = ?
            ORDER BY timestamp ASC
        """
        params: list[object] = [exchange, symbol, timeframe]
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            Candle(
                timestamp=datetime.fromisoformat(row[0]),
                symbol=row[1],
                timeframe=row[2],
                open=row[3],
                high=row[4],
                low=row[5],
                close=row[6],
                volume=row[7],
            )
            for row in rows
        ]
