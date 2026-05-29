"""Dynamic volatility detection for adaptive trading."""
from __future__ import annotations

from collections import deque
from statistics import stdev

from .models import MarketTick


class VolatilityDetector:
    """Detects market volatility in real-time and adapts thresholds."""

    def __init__(self, lookback: int = 20) -> None:
        self.lookback = lookback
        self._returns: deque[float] = deque(maxlen=lookback)
        self._prices: deque[float] = deque(maxlen=lookback + 1)

    def on_tick(self, tick: MarketTick) -> float:
        """Update with new tick and return current volatility (0.0 to 1.0)."""
        self._prices.append(tick.close)

        if len(self._prices) > 1:
            prev_price = self._prices[-2]
            returns = (tick.close - prev_price) / prev_price if prev_price > 0 else 0.0
            self._returns.append(abs(returns))

        if len(self._returns) < 2:
            return 0.5  # Default neutral

        volatility = stdev(list(self._returns)) if len(self._returns) > 1 else 0.0
        return min(1.0, volatility * 100)  # Normalize to 0-1


class AdaptiveThresholds:
    """Adjusts EMA/RSI thresholds based on volatility."""

    def __init__(self, base_rsi_buy: float = 70.0, base_rsi_sell: float = 30.0) -> None:
        self.base_rsi_buy = base_rsi_buy
        self.base_rsi_sell = base_rsi_sell

    def get_rsi_thresholds(self, volatility: float) -> tuple[float, float]:
        """
        Get RSI buy/sell thresholds adjusted for volatility.
        
        High volatility → wider thresholds (more conservative)
        Low volatility → tighter thresholds (more aggressive)
        """
        adjustment = volatility * 20  # 0-20% adjustment
        buy_threshold = self.base_rsi_buy - adjustment  # More buy signals in high vol
        sell_threshold = self.base_rsi_sell + adjustment  # More sell signals in high vol
        return buy_threshold, sell_threshold
