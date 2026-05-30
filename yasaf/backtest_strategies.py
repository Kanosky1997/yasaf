"""Strategy backtesting implementations."""
from __future__ import annotations

from enum import Enum

import numpy as np


class Signal(Enum):
    """Trading signal."""
    BUY = 1
    SELL = -1
    HOLD = 0


class RSI:
    """RSI strategy."""
    def __init__(self, period: int = 14, buy: float = 30.0, sell: float = 70.0) -> None:
        self.period = period
        self.buy = buy
        self.sell = sell

    def evaluate(self, prices: list[float]) -> Signal:
        """Evaluate signal."""
        if len(prices) < self.period:
            return Signal.HOLD
        p = prices[-self.period:]
        gains = [max(p[i] - p[i - 1], 0) for i in range(1, len(p))]
        losses = [max(p[i - 1] - p[i], 0) for i in range(1, len(p))]
        ag = np.mean(gains)
        al = np.mean(losses)
        rsi_val = 100 - (100 / (1 + ag / al)) if al > 0 else 100
        if rsi_val < self.buy:
            return Signal.BUY
        elif rsi_val > self.sell:
            return Signal.SELL
        return Signal.HOLD


class BollingerBands:
    """Bollinger Bands strategy."""
    def __init__(self, period: int = 20, std: float = 2.0) -> None:
        self.period = period
        self.std = std

    def evaluate(self, prices: list[float]) -> Signal:
        """Evaluate signal."""
        if len(prices) < self.period:
            return Signal.HOLD
        recent = prices[-self.period:]
        mean = np.mean(recent)
        std = np.std(recent)
        upper = mean + self.std * std
        lower = mean - self.std * std
        curr = prices[-1]
        if curr < lower:
            return Signal.BUY
        elif curr > upper:
            return Signal.SELL
        return Signal.HOLD


class MACD:
    """MACD strategy."""
    def __init__(self, fast: int = 12, slow: int = 26) -> None:
        self.fast = fast
        self.slow = slow

    def evaluate(self, prices: list[float]) -> Signal:
        """Evaluate signal."""
        if len(prices) < self.slow:
            return Signal.HOLD
        p = prices[-self.slow :]
        fast_ema = self._ema(p, self.fast)
        slow_ema = self._ema(p, self.slow)
        macd = fast_ema - slow_ema
        if macd > 0:
            return Signal.BUY
        else:
            return Signal.SELL

    @staticmethod
    def _ema(prices: list[float], period: int) -> float:
        """Calculate EMA."""
        m = 2 / (period + 1)
        e = prices[0]
        for p in prices[1:]:
            e = (p - e) * m + e
        return e


class Stochastic:
    """Stochastic Oscillator strategy."""
    def __init__(self, period: int = 14) -> None:
        self.period = period

    def evaluate(self, prices: list[float]) -> Signal:
        """Evaluate signal."""
        if len(prices) < self.period:
            return Signal.HOLD
        recent = prices[-self.period :]
        high = max(recent)
        low = min(recent)
        k = 100 * (prices[-1] - low) / (high - low) if high > low else 50
        if k < 20:
            return Signal.BUY
        elif k > 80:
            return Signal.SELL
        return Signal.HOLD


class TrendFollow:
    """Simple trend following."""
    def __init__(self, fast: int = 9, slow: int = 21) -> None:
        self.fast = fast
        self.slow = slow

    def evaluate(self, prices: list[float]) -> Signal:
        """Evaluate signal."""
        if len(prices) < self.slow:
            return Signal.HOLD
        fast_ma = np.mean(prices[-self.fast :])
        slow_ma = np.mean(prices[-self.slow :])
        if fast_ma > slow_ma:
            return Signal.BUY
        elif fast_ma < slow_ma:
            return Signal.SELL
        return Signal.HOLD


class VolatilityBreakout:
    """Volatility breakout strategy."""
    def __init__(self, period: int = 20) -> None:
        self.period = period

    def evaluate(self, prices: list[float]) -> Signal:
        """Evaluate signal."""
        if len(prices) < self.period:
            return Signal.HOLD
        recent = prices[-self.period :]
        high = max(recent)
        low = min(recent)
        if prices[-1] > high * 1.01:
            return Signal.BUY
        elif prices[-1] < low * 0.99:
            return Signal.SELL
        return Signal.HOLD


def backtest(prices: list[float], strategy: object) -> dict:
    """Backtest strategy and return metrics."""
    signals = [strategy.evaluate(prices[: i + 1]) for i in range(len(prices))]

    trades = []
    in_trade = False
    entry = 0.0

    for i in range(len(signals)):
        if signals[i] == Signal.BUY and not in_trade:
            in_trade = True
            entry = prices[i]
        elif signals[i] == Signal.SELL and in_trade:
            trades.append((prices[i] - entry) / entry)
            in_trade = False

    if not trades:
        return {
            "name": strategy.__class__.__name__,
            "params": str(strategy.__dict__),
            "trades": 0,
            "win_rate": 0.0,
            "sharpe": 0.0,
            "profit": 0.0,
            "max_drawdown": 0.0,
        }

    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t < 0]

    win_rate = len(wins) / len(trades)
    profit = sum(trades)
    sharpe = (np.mean(trades) / np.std(trades) * np.sqrt(252)) if np.std(trades) > 0 else 0

    # Max drawdown
    cum = np.cumprod(1 + np.array(trades))
    max_dd = np.min(cum) / np.max(cum) if len(cum) > 0 else 0.0

    return {
        "name": strategy.__class__.__name__,
        "params": str(strategy.__dict__),
        "trades": len(trades),
        "win_rate": win_rate,
        "sharpe": sharpe,
        "profit": profit,
        "max_drawdown": max_dd,
    }
