from __future__ import annotations

import logging
from dataclasses import dataclass

from .broker import Portfolio
from .models import MarketTick, Side, Signal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskLimits:
    max_position_fraction: float = 0.25
    max_trade_fraction: float = 0.05
    min_confidence: float = 0.05


class RiskManager:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def size_order(
        self,
        portfolio: Portfolio,
        tick: MarketTick,
        signal: Signal,
        prices: dict[str, float] | None = None,
    ) -> float:
        if signal.side is Side.HOLD or signal.confidence < self.limits.min_confidence:
            return 0.0

        if tick.close <= 0:
            logger.warning(f"Invalid price {tick.close} for {tick.symbol}, rejecting order.")
            return 0.0

        mark_prices = {tick.symbol: tick.close}
        if prices:
            mark_prices.update(prices)
            mark_prices[tick.symbol] = tick.close

        equity = portfolio.equity(mark_prices)
        current_qty = portfolio.positions.get(tick.symbol, 0.0)
        current_value = abs(current_qty * tick.close)
        max_position_value = equity * self.limits.max_position_fraction
        max_trade_value = equity * self.limits.max_trade_fraction * signal.confidence

        if signal.side is Side.BUY:
            available_position_value = max(0.0, max_position_value - current_value)
            budget = min(portfolio.cash, available_position_value, max_trade_value)
            return max(0.0, round(budget / tick.close, 8))

        return max(0.0, min(abs(current_qty), round(max_trade_value / tick.close, 8)))
