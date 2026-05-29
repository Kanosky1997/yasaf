from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True)
class MarketTick:
    timestamp: datetime
    symbol: str
    close: float


@dataclass(frozen=True)
class Candle:
    timestamp: datetime
    symbol: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: float

    def as_tick(self) -> MarketTick:
        return MarketTick(timestamp=self.timestamp, symbol=self.symbol, close=self.close)


@dataclass(frozen=True)
class Signal:
    side: Side
    confidence: float
    reason: str


@dataclass(frozen=True)
class Order:
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    price: float
    reason: str


@dataclass(frozen=True)
class Fill:
    order: Order
    commission: float


@dataclass(frozen=True)
class Position:
    symbol: str
    quantity: float = 0.0
    average_price: float = 0.0

    @property
    def market_value(self) -> float:
        return self.quantity * self.average_price
