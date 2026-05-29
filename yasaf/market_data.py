from __future__ import annotations

from datetime import datetime, timezone

from .models import Candle


def fetch_ohlcv(
    exchange_id: str,
    symbol: str,
    timeframe: str = "1h",
    limit: int = 200,
    since: int | None = None,
) -> list[Candle]:
    try:
        import ccxt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("CCXT is not installed. Run: python -m pip install -e .") from exc

    exchange_id = exchange_id.lower()
    exchange_cls = getattr(ccxt, exchange_id, None)
    if exchange_cls is None:
        valid = sorted([x for x in dir(ccxt) if not x.startswith('_')][:10])
        raise ValueError(f"Unknown CCXT exchange: {exchange_id}. Try: {', '.join(valid)}")

    exchange = exchange_cls({"enableRateLimit": True})
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
    candles: list[Candle] = []
    for timestamp_ms, open_, high, low, close, volume in rows:
        candles.append(
            Candle(
                timestamp=datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).replace(tzinfo=None),
                symbol=symbol,
                timeframe=timeframe,
                open=float(open_),
                high=float(high),
                low=float(low),
                close=float(close),
                volume=float(volume),
            )
        )
    return candles
