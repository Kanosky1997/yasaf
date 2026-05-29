from __future__ import annotations

from collections import deque

from .models import MarketTick, Side, Signal


def ema(values: list[float], period: int) -> float:
    if period <= 0:
        raise ValueError("EMA period must be positive.")
    if not values:
        raise ValueError("EMA requires at least one value.")

    multiplier = 2 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = (value - result) * multiplier + result
    return result


def rsi(values: list[float], period: int = 14) -> float:
    if period <= 0:
        raise ValueError("RSI period must be positive.")
    if len(values) <= period:
        return 50.0

    gains: list[float] = []
    losses: list[float] = []
    for previous, current in zip(values[-period - 1 : -1], values[-period:]):
        change = current - previous
        gains.append(max(change, 0.0))
        losses.append(abs(min(change, 0.0)))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period
    if average_loss == 0:
        return 100.0
    relative_strength = average_gain / average_loss
    return 100 - (100 / (1 + relative_strength))


class MovingAverageCrossoverStrategy:
    def __init__(self, short_window: int = 5, long_window: int = 20) -> None:
        if short_window <= 0 or long_window <= 0:
            raise ValueError("Windows must be positive.")
        if short_window >= long_window:
            raise ValueError("short_window must be lower than long_window.")

        self.short_window = short_window
        self.long_window = long_window
        self._prices: deque[float] = deque(maxlen=long_window)
        self._last_relation: int | None = None

    def on_tick(self, tick: MarketTick) -> Signal:
        self._prices.append(tick.close)
        if len(self._prices) < self.long_window:
            return Signal(Side.HOLD, 0.0, "warming_up")

        prices = list(self._prices)
        short_ma = sum(prices[-self.short_window :]) / self.short_window
        long_ma = sum(prices) / self.long_window
        relation = 1 if short_ma > long_ma else -1 if short_ma < long_ma else 0

        if self._last_relation is None:
            self._last_relation = relation
            if relation > 0:
                distance = abs(short_ma - long_ma) / tick.close
                return Signal(Side.BUY, min(1.0, distance * 50), "initial_bullish_alignment")
            return Signal(Side.HOLD, 0.0, "baseline_established")

        previous = self._last_relation
        self._last_relation = relation

        distance = abs(short_ma - long_ma) / tick.close
        confidence = min(1.0, distance * 50)

        if previous <= 0 < relation:
            return Signal(Side.BUY, confidence, "short_ma_crossed_above_long_ma")
        if previous >= 0 > relation:
            return Signal(Side.SELL, confidence, "short_ma_crossed_below_long_ma")
        return Signal(Side.HOLD, confidence, "no_cross")


class EmaRsiStrategy:
    def __init__(
        self,
        fast_ema: int = 12,
        slow_ema: int = 26,
        rsi_period: int = 14,
        rsi_buy_max: float = 70.0,
        rsi_sell_min: float = 30.0,
    ) -> None:
        if fast_ema <= 0 or slow_ema <= 0 or rsi_period <= 0:
            raise ValueError("fast_ema, slow_ema, and rsi_period must be positive.")
        if fast_ema >= slow_ema:
            raise ValueError("fast_ema must be lower than slow_ema.")
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.rsi_period = rsi_period
        self.rsi_buy_max = rsi_buy_max
        self.rsi_sell_min = rsi_sell_min
        self._prices: deque[float] = deque(maxlen=max(slow_ema * 3, rsi_period + 2))
        self._last_relation: int | None = None

    def on_tick(self, tick: MarketTick) -> Signal:
        self._prices.append(tick.close)
        if len(self._prices) < self.slow_ema:
            return Signal(Side.HOLD, 0.0, "warming_up")

        prices = list(self._prices)
        fast = ema(prices, self.fast_ema)
        slow = ema(prices, self.slow_ema)
        current_rsi = rsi(prices, self.rsi_period)
        relation = 1 if fast > slow else -1 if fast < slow else 0
        distance = abs(fast - slow) / tick.close
        confidence = min(1.0, max(0.05, distance * 100))

        if self._last_relation is None:
            self._last_relation = relation
            if relation > 0 and current_rsi < self.rsi_buy_max:
                return Signal(Side.BUY, confidence, f"initial_ema_bullish_rsi_{current_rsi:.1f}")
            return Signal(Side.HOLD, 0.0, "baseline_established")

        previous = self._last_relation
        self._last_relation = relation

        if previous <= 0 < relation and current_rsi < self.rsi_buy_max:
            return Signal(Side.BUY, confidence, f"ema_bullish_cross_rsi_{current_rsi:.1f}")
        if (previous >= 0 > relation) or (current_rsi > self.rsi_sell_min and relation < 0):
            return Signal(Side.SELL, confidence, f"ema_bearish_or_rsi_exit_{current_rsi:.1f}")
        return Signal(Side.HOLD, confidence, f"hold_rsi_{current_rsi:.1f}")
