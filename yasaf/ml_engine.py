"""ML-based prediction engine for adaptive trading signals."""
from __future__ import annotations

from collections import deque

import numpy as np


class SimpleLSTMPredictor:
    """
    Lightweight LSTM-inspired predictor (without tensorflow initially).
    Uses exponential moving averages of price changes to predict direction.
    This is a simplified version - can be upgraded to real LSTM later.
    """

    def __init__(self, lookback: int = 20) -> None:
        self.lookback = lookback
        self._prices: deque[float] = deque(maxlen=lookback + 1)
        self._confidence: float = 0.5

    def on_tick(self, price: float) -> tuple[str, float]:
        """
        Predict price direction and confidence.
        Returns: ("BUY", confidence) or ("SELL", confidence) or ("HOLD", confidence)
        """
        self._prices.append(price)

        if len(self._prices) < 2:
            return "HOLD", 0.5

        prices = list(self._prices)

        # Calculate momentum indicators
        returns = np.array([(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))])
        momentum = np.mean(returns[-5:])  # Short-term momentum
        mean_return = np.mean(returns)  # Long-term average

        # Predict based on momentum crossover
        prediction = "HOLD"
        confidence = 0.5

        if momentum > mean_return * 1.2:  # Strong uptrend
            prediction = "BUY"
            confidence = min(0.95, 0.5 + abs(momentum) * 100)
        elif momentum < mean_return * 0.8:  # Strong downtrend
            prediction = "SELL"
            confidence = min(0.95, 0.5 + abs(momentum) * 100)
        else:
            prediction = "HOLD"
            confidence = 0.5

        return prediction, confidence


class VolatilityAdjustedRSI:
    """RSI that adjusts sensitivity based on market volatility."""

    def __init__(self, period: int = 14) -> None:
        self.period = period
        self._prices: deque[float] = deque(maxlen=period + 10)

    def on_tick(self, price: float) -> tuple[float, float]:
        """
        Calculate RSI and volatility adjustment factor.
        Returns: (rsi_value, volatility_factor) where factor adjusts thresholds
        """
        self._prices.append(price)

        if len(self._prices) <= self.period:
            return 50.0, 1.0

        prices = list(self._prices)

        # Standard RSI calculation
        gains = []
        losses = []
        for i in range(1, len(prices)):
            change = prices[i] - prices[i - 1]
            if change > 0:
                gains.append(change)
                losses.append(0.0)
            else:
                gains.append(0.0)
                losses.append(abs(change))

        avg_gain = np.mean(gains[-self.period :])
        avg_loss = np.mean(losses[-self.period :])

        if avg_loss == 0:
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100 - (100 / (1 + rs))

        # Calculate volatility
        recent_returns = np.array([(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))])
        volatility = np.std(recent_returns[-10:]) if len(recent_returns) >= 10 else 0.01
        volatility_factor = min(2.0, max(0.5, 1.0 + volatility * 10))  # 0.5x to 2x adjustment

        return rsi, volatility_factor
