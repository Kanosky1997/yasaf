from __future__ import annotations

import time
from collections.abc import Callable

from .agent import TradingAgent
from .market_data import fetch_ohlcv
from .models import Order


def run_paper_trading(
    exchange: str,
    symbol: str,
    timeframe: str = "1m",
    poll_seconds: int = 60,
    iterations: int | None = None,
    agent: TradingAgent | None = None,
    on_order: Callable[[Order], None] | None = None,
) -> TradingAgent:
    agent = agent or TradingAgent()
    seen: set[str] = set()
    loops = 0

    while iterations is None or loops < iterations:
        candles = fetch_ohlcv(exchange, symbol, timeframe=timeframe, limit=2)
        for candle in candles:
            key = candle.timestamp.isoformat()
            if key in seen:
                continue
            seen.add(key)
            order = agent.on_tick(candle.as_tick())
            if order and on_order:
                on_order(order)

        loops += 1
        if iterations is None or loops < iterations:
            time.sleep(poll_seconds)

    return agent
