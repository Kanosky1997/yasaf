from datetime import datetime
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from yasaf.data import CandleStore
from yasaf.models import Candle


class CandleStoreTests(unittest.TestCase):
    def test_candle_store_round_trips_sqlite(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            store = CandleStore(Path(tmp_dir) / "yasaf.sqlite")
            candles = [
                Candle(
                    timestamp=datetime(2026, 1, 1, 12),
                    symbol="BTC/USDT",
                    timeframe="1h",
                    open=100.0,
                    high=110.0,
                    low=90.0,
                    close=105.0,
                    volume=12.0,
                )
            ]

            saved = store.save_candles("binance", candles)
            loaded = store.load_candles("binance", "BTC/USDT", "1h")

        self.assertEqual(saved, 1)
        self.assertEqual(loaded, candles)


if __name__ == "__main__":
    unittest.main()
