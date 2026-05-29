from datetime import datetime
import unittest

from yasaf.dashboard import _close_paper_position, _make_agent, _portfolio_pnl, _run_live_batch
from yasaf.models import Candle, Order, Side


class LiveControlTests(unittest.TestCase):
    def test_take_profit_closes_paper_position(self) -> None:
        agent = _make_agent(2, 4, 3, 0.25, 0.5, 0.0, 100_000.0)
        agent.broker.execute(Order(datetime(2026, 1, 1), "TEST/USD", Side.BUY, 10.0, 100.0, "seed"))
        entry_prices = {"TEST/USD": 100.0}

        rows, processed, skipped = _run_live_batch(
            agent=agent,
            candles=[Candle(datetime(2026, 1, 2), "TEST/USD", "1m", 103.0, 103.0, 103.0, 103.0, 1.0)],
            exchange="test",
            symbol="TEST/USD",
            timeframe="1m",
            seen=set(),
            allow_duplicates=True,
            take_profit_pct=2.0,
            stop_loss_pct=1.0,
            entry_prices=entry_prices,
        )

        self.assertEqual(processed, 1)
        self.assertEqual(skipped, 0)
        self.assertEqual(rows[-1]["signal"], "SELL")
        self.assertEqual(rows[-1]["reason"], "take_profit_2.00%")
        self.assertEqual(agent.broker.portfolio.positions.get("TEST/USD"), 0.0)
        self.assertNotIn("TEST/USD", entry_prices)

    def test_manual_close_updates_pnl(self) -> None:
        agent = _make_agent(2, 4, 3, 0.25, 0.5, 0.0, 100_000.0)
        agent.broker.execute(Order(datetime(2026, 1, 1), "TEST/USD", Side.BUY, 10.0, 100.0, "seed"))

        order = _close_paper_position(
            broker=agent.broker,
            symbol="TEST/USD",
            price=105.0,
            reason="manual_close",
        )
        pnl = _portfolio_pnl(
            broker=agent.broker,
            starting_cash=100_000.0,
            latest_prices={"TEST/USD": 105.0},
            entry_prices={},
        )

        self.assertIsNotNone(order)
        self.assertEqual(agent.broker.portfolio.positions.get("TEST/USD"), 0.0)
        self.assertGreater(pnl["total_pnl"], 0)


if __name__ == "__main__":
    unittest.main()
