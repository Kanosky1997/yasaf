from datetime import datetime, timedelta
import unittest

from yasaf.agent import TradingAgent
from yasaf.backtest import run_backtest
from yasaf.broker import PaperBroker
from yasaf.models import MarketTick
from yasaf.risk import RiskLimits, RiskManager
from yasaf.strategy import MovingAverageCrossoverStrategy


class BacktestTests(unittest.TestCase):
    def test_backtest_returns_metrics(self) -> None:
        start = datetime(2026, 1, 1, 9, 30)
        prices = [100, 101, 102, 103, 104, 105, 104, 103, 102, 101, 100, 99]
        ticks = [
            MarketTick(timestamp=start + timedelta(days=index), symbol="YSF", close=price)
            for index, price in enumerate(prices)
        ]
        agent = TradingAgent(
            strategy=MovingAverageCrossoverStrategy(short_window=2, long_window=4),
            risk_manager=RiskManager(RiskLimits(max_position_fraction=0.5, max_trade_fraction=0.2, min_confidence=0.0)),
            broker=PaperBroker(starting_cash=10_000.0, commission_per_order=0.0),
        )

        result = run_backtest(ticks, agent)

        self.assertGreater(result.final_equity, 0)
        self.assertGreaterEqual(result.max_drawdown, 0)
        self.assertGreater(result.orders, 0)


if __name__ == "__main__":
    unittest.main()
