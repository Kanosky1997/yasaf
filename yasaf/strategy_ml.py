"""ML-Adaptive Trading Strategy combining EMA, RSI, Volatility, and LSTM predictions."""
from __future__ import annotations

from collections import deque

from .ml_engine import SimpleLSTMPredictor, VolatilityAdjustedRSI
from .models import MarketTick, Side, Signal
from .strategy import ema, rsi
from .volatility import AdaptiveThresholds, VolatilityDetector


class MLAdaptiveStrategy:
    """
    Combines EMA-RSI with ML predictions and volatility adaptation.
    
    Components:
    - EMA crossover (trend detection)
    - RSI with volatility adjustment (overbought/oversold)
    - LSTM-inspired momentum predictor (direction forecast)
    - Volatility detector (risk adaptation)
    
    Adjusts thresholds and confidence in real-time based on market conditions.
    """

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

        self.fast_ema_period = fast_ema
        self.slow_ema_period = slow_ema
        self.rsi_period = rsi_period

        # Core indicators
        self._prices: deque[float] = deque(maxlen=max(slow_ema * 3, rsi_period + 10))
        self._last_ema_relation: int | None = None

        # ML components
        self.volatility_detector = VolatilityDetector(lookback=20)
        self.adaptive_thresholds = AdaptiveThresholds(rsi_buy_max, rsi_sell_min)
        self.lstm_predictor = SimpleLSTMPredictor(lookback=20)
        self.volatility_rsi = VolatilityAdjustedRSI(rsi_period)

    def on_tick(self, tick: MarketTick) -> Signal:
        """Evaluate market tick and return trading signal with adaptive confidence."""
        self._prices.append(tick.close)

        # Warm-up phase
        if len(self._prices) < self.slow_ema_period:
            return Signal(Side.HOLD, 0.0, "warming_up")

        prices = list(self._prices)

        # --- Calculate indicators ---
        fast_ema = ema(prices, self.fast_ema_period)
        slow_ema = ema(prices, self.slow_ema_period)
        current_rsi_raw = rsi(prices, self.rsi_period)

        # Get volatility-adjusted RSI and thresholds
        volatility = self.volatility_detector.on_tick(tick)
        current_rsi_adj, volatility_factor = self.volatility_rsi.on_tick(tick.close)
        buy_threshold, sell_threshold = self.adaptive_thresholds.get_rsi_thresholds(volatility)

        # Get ML prediction
        lstm_signal, lstm_confidence = self.lstm_predictor.on_tick(tick.close)

        # --- Calculate trend ---
        current_relation = 1 if fast_ema > slow_ema else (-1 if fast_ema < slow_ema else 0)
        ema_distance = abs(fast_ema - slow_ema) / tick.close
        ema_confidence = min(1.0, max(0.05, ema_distance * 100))

        # --- Trading Logic ---
        if self._last_ema_relation is None:
            self._last_ema_relation = current_relation
            if current_relation > 0 and current_rsi_raw < buy_threshold:
                combined_confidence = (ema_confidence + lstm_confidence) / 2
                return Signal(
                    Side.BUY,
                    combined_confidence,
                    f"ml_initial_bullish_vol_{volatility:.2f}_rsi_{current_rsi_raw:.0f}",
                )
            return Signal(Side.HOLD, 0.0, "ml_baseline_neutral")

        previous_relation = self._last_ema_relation
        self._last_ema_relation = current_relation

        # --- BUY Signal ---
        bullish_crossover = previous_relation <= 0 < current_relation
        lstm_bullish = lstm_signal == "BUY"
        rsi_buy_zone = current_rsi_raw < buy_threshold

        if (bullish_crossover or lstm_bullish) and rsi_buy_zone:
            # Combine multiple signals
            signals_aligned = sum(
                [bullish_crossover, lstm_bullish, current_relation > 0]
            )
            combined_confidence = min(0.95, 0.3 + (signals_aligned * 0.3) + (1 - volatility) * 0.1)
            return Signal(
                Side.BUY,
                combined_confidence,
                f"ml_buy_vol_{volatility:.2f}_rsi_{current_rsi_raw:.0f}_lstm_{lstm_signal}",
            )

        # --- SELL Signal ---
        bearish_crossover = previous_relation >= 0 > current_relation
        lstm_bearish = lstm_signal == "SELL"
        rsi_sell_zone = current_rsi_raw > sell_threshold

        if (bearish_crossover or rsi_sell_zone or lstm_bearish) and current_relation <= 0:
            signals_aligned = sum([bearish_crossover, rsi_sell_zone, lstm_bearish])
            combined_confidence = min(0.95, 0.3 + (signals_aligned * 0.3) + volatility * 0.1)
            return Signal(
                Side.SELL,
                combined_confidence,
                f"ml_sell_vol_{volatility:.2f}_rsi_{current_rsi_raw:.0f}_lstm_{lstm_signal}",
            )

        # --- HOLD ---
        return Signal(Side.HOLD, 0.5, f"ml_hold_vol_{volatility:.2f}_rsi_{current_rsi_raw:.0f}")
