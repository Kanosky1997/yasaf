from datetime import datetime, timedelta
import unittest

from yasaf.models import MarketTick, Side
from yasaf.strategy import EmaRsiStrategy, ema, rsi


class StrategyTests(unittest.TestCase):
    def test_ema_and_rsi_are_bounded(self) -> None:
        values = [100, 101, 102, 101, 103, 104, 105]

        self.assertGreaterEqual(ema(values, 3), min(values))
        self.assertLessEqual(ema(values, 3), max(values))
        self.assertGreaterEqual(rsi(values, 3), 0)
        self.assertLessEqual(rsi(values, 3), 100)


    def test_ema_rsi_strategy_can_emit_buy(self) -> None:
        strategy = EmaRsiStrategy(fast_ema=2, slow_ema=4, rsi_period=3, rsi_buy_max=101)
        start = datetime(2026, 1, 1, 9, 30)
        signals = [
            strategy.on_tick(MarketTick(start + timedelta(minutes=index), "YSF", price))
            for index, price in enumerate([100, 101, 102, 103, 104])
        ]

        self.assertTrue(any(signal.side is Side.BUY for signal in signals))


if __name__ == "__main__":
    unittest.main()
