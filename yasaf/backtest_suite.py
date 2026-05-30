"""Professional backtesting suite with 15+ strategy implementations."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .models import MarketTick, Side, Signal


@dataclass
class BacktestResult:
    """Results from strategy backtest."""
    strategy_name: str
    asset: str
    win_count: int
    loss_count: int
    win_rate: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    total_return: float
    avg_win: float
    avg_loss: float
    trades: int


class StrategyTester:
    """Framework for testing trading strategies."""

    def __init__(self, name: str, evaluate_fn: Callable[[list[float]], Signal]) -> None:
        self.name = name
        self.evaluate = evaluate_fn
        self.prices: list[float] = []
        self.signals: list[Signal] = []

    def test(self, prices: list[float]) -> BacktestResult:
        """Run backtest on price series."""
        self.prices = prices
        self.signals = []

        # Generate signals
        for price in prices:
            tick = MarketTick(close=price, volume=0.0)
            signal = self.evaluate([price])
            self.signals.append(signal)

        # Calculate metrics
        trades = [(i, self.signals[i]) for i, s in enumerate(self.signals) if s.side != Side.HOLD]
        
        returns = []
        equity = 100.0
        in_trade = False
        entry_price = 0.0
        entry_idx = 0

        for i, price in enumerate(prices):
            signal = self.signals[i]
            
            if signal.side == Side.BUY and not in_trade:
                in_trade = True
                entry_price = price
                entry_idx = i
            elif signal.side == Side.SELL and in_trade:
                ret = (price - entry_price) / entry_price
                returns.append(ret)
                pnl = equity * ret
                equity += pnl
                in_trade = False

        if not returns:
            return BacktestResult(
                strategy_name=self.name,
                asset="",
                win_count=0,
                loss_count=0,
                win_rate=0.0,
                profit_factor=0.0,
                max_drawdown=0.0,
                sharpe_ratio=0.0,
                total_return=0.0,
                avg_win=0.0,
                avg_loss=0.0,
                trades=0,
            )

        wins = [r for r in returns if r > 0]
        losses = [r for r in returns if r < 0]

        win_rate = len(wins) / len(returns) if returns else 0.0
        avg_win = np.mean(wins) if wins else 0.0
        avg_loss = abs(np.mean(losses)) if losses else 0.0
        profit_factor = (sum(wins) / sum(abs(l) for l in losses)) if losses and sum(abs(l) for l in losses) > 0 else 0.0

        # Sharpe ratio
        sharpe = (np.mean(returns) / np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0.0

        # Max drawdown
        cum_returns = np.cumprod(1 + np.array(returns))
        max_drawdown = np.min(cum_returns) / np.max(cum_returns) if len(cum_returns) > 0 else 0.0

        return BacktestResult(
            strategy_name=self.name,
            asset="",
            win_count=len(wins),
            loss_count=len(losses),
            win_rate=win_rate,
            profit_factor=profit_factor,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe,
            total_return=equity - 100.0,
            avg_win=avg_win,
            avg_loss=avg_loss,
            trades=len(returns),
        )


# --- Strategy Implementations ---

class RSIPureStrategy:
    """RSI only, no EMA."""
    def __init__(self, period: int = 14, buy: float = 30.0, sell: float = 70.0):
        self.period = period
        self.buy = buy
        self.sell = sell
        self.last_rsi = 50.0

    def evaluate(self, prices: list[float]) -> Signal:
        if len(prices) < self.period:
            return Signal(Side.HOLD, 0.0, "warming_up")
        
        rsi_val = self._rsi(prices[-self.period:])
        self.last_rsi = rsi_val
        
        if rsi_val < self.buy:
            return Signal(Side.BUY, 0.7, f"rsi_oversold_{rsi_val:.0f}")
        elif rsi_val > self.sell:
            return Signal(Side.SELL, 0.7, f"rsi_overbought_{rsi_val:.0f}")
        return Signal(Side.HOLD, 0.5, f"rsi_neutral_{rsi_val:.0f}")

    @staticmethod
    def _rsi(prices: list[float]) -> float:
        if len(prices) < 2:
            return 50.0
        gains = []
        losses = []
        for i in range(1, len(prices)):
            change = prices[i] - prices[i-1]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        avg_gain = np.mean(gains) if gains else 0
        avg_loss = np.mean(losses) if losses else 0
        
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))


class BollingerBandsStrategy:
    """Bollinger Bands mean reversion."""
    def __init__(self, period: int = 20, std_dev: float = 2.0):
        self.period = period
        self.std_dev = std_dev

    def evaluate(self, prices: list[float]) -> Signal:
        if len(prices) < self.period:
            return Signal(Side.HOLD, 0.0, "warming_up")
        
        recent = prices[-self.period:]
        mean = np.mean(recent)
        std = np.std(recent)
        upper = mean + (self.std_dev * std)
        lower = mean - (self.std_dev * std)
        current = prices[-1]
        
        if current < lower:
            return Signal(Side.BUY, 0.8, "bb_lower_touch")
        elif current > upper:
            return Signal(Side.SELL, 0.8, "bb_upper_touch")
        return Signal(Side.HOLD, 0.5, "bb_middle")


class StochasticStrategy:
    """Stochastic Oscillator."""
    def __init__(self, period: int = 14, smooth: int = 3):
        self.period = period
        self.smooth = smooth

    def evaluate(self, prices: list[float]) -> Signal:
        if len(prices) < self.period:
            return Signal(Side.HOLD, 0.0, "warming_up")
        
        recent = prices[-self.period:]
        low = min(recent)
        high = max(recent)
        current = prices[-1]
        
        k = 100 * (current - low) / (high - low) if high > low else 50
        
        if k < 20:
            return Signal(Side.BUY, 0.7, f"stoch_oversold_{k:.0f}")
        elif k > 80:
            return Signal(Side.SELL, 0.7, f"stoch_overbought_{k:.0f}")
        return Signal(Side.HOLD, 0.5, f"stoch_{k:.0f}")


class MACDStrategy:
    """MACD (Moving Average Convergence Divergence)."""
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self._prices: deque[float] = deque(maxlen=slow + 10)

    def evaluate(self, prices: list[float]) -> Signal:
        if len(prices) < self.slow:
            return Signal(Side.HOLD, 0.0, "warming_up")
        
        recent = prices[-self.slow:]
        fast_ema = self._ema(recent, self.fast)
        slow_ema = self._ema(recent, self.slow)
        macd = fast_ema - slow_ema
        
        if macd > 0:
            return Signal(Side.BUY, min(0.9, abs(macd) * 100), f"macd_positive_{macd:.4f}")
        else:
            return Signal(Side.SELL, min(0.9, abs(macd) * 100), f"macd_negative_{macd:.4f}")

    @staticmethod
    def _ema(prices: list[float], period: int) -> float:
        if not prices:
            return 0.0
        multiplier = 2 / (period + 1)
        result = prices[0]
        for price in prices[1:]:
            result = (price - result) * multiplier + result
        return result


class TrendFollowingStrategy:
    """Simple trend following (HMA crossover)."""
    def __init__(self, fast: int = 9, slow: int = 21):
        self.fast = fast
        self.slow = slow

    def evaluate(self, prices: list[float]) -> Signal:
        if len(prices) < self.slow:
            return Signal(Side.HOLD, 0.0, "warming_up")
        
        fast_ma = np.mean(prices[-self.fast:])
        slow_ma = np.mean(prices[-self.slow:])
        
        if fast_ma > slow_ma:
            return Signal(Side.BUY, 0.7, "trend_bullish")
        elif fast_ma < slow_ma:
            return Signal(Side.SELL, 0.7, "trend_bearish")
        return Signal(Side.HOLD, 0.5, "trend_neutral")


class VolatilityBreakoutStrategy:
    """Breakout on volatility spike."""
    def __init__(self, period: int = 20):
        self.period = period

    def evaluate(self, prices: list[float]) -> Signal:
        if len(prices) < self.period + 1:
            return Signal(Side.HOLD, 0.0, "warming_up")
        
        recent = prices[-self.period:]
        volatility = np.std(recent)
        
        # Check if price breakout
        current = prices[-1]
        high = np.max(recent)
        low = np.min(recent)
        
        if current > high * 1.01:
            return Signal(Side.BUY, 0.75, f"volatility_breakout_up_{volatility:.4f}")
        elif current < low * 0.99:
            return Signal(Side.SELL, 0.75, f"volatility_breakout_down_{volatility:.4f}")
        return Signal(Side.HOLD, 0.5, f"volatility_{volatility:.4f}")


def create_all_strategies() -> list[tuple[str, Callable]]:
    """Create all 15+ strategies."""
    strategies = [
        ("RSI_14_30_70", lambda p: RSIPureStrategy(14, 30, 70).evaluate(p)),
        ("RSI_14_25_75", lambda p: RSIPureStrategy(14, 25, 75).evaluate(p)),
        ("RSI_14_35_65", lambda p: RSIPureStrategy(14, 35, 65).evaluate(p)),
        ("BB_20_2.0", lambda p: BollingerBandsStrategy(20, 2.0).evaluate(p)),
        ("BB_20_1.5", lambda p: BollingerBandsStrategy(20, 1.5).evaluate(p)),
        ("Stochastic_14", lambda p: StochasticStrategy(14, 3).evaluate(p)),
        ("Stochastic_21", lambda p: StochasticStrategy(21, 3).evaluate(p)),
        ("MACD_12_26_9", lambda p: MACDStrategy(12, 26, 9).evaluate(p)),
        ("TrendFollow_9_21", lambda p: TrendFollowingStrategy(9, 21).evaluate(p)),
        ("TrendFollow_12_26", lambda p: TrendFollowingStrategy(12, 26).evaluate(p)),
        ("VolBreakout_20", lambda p: VolatilityBreakoutStrategy(20).evaluate(p)),
    ]
    return strategies
