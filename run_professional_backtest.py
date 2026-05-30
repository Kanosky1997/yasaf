#!/usr/bin/env python3
"""Comprehensive backtest runner for all strategies."""
from __future__ import annotations

from datetime import datetime, timedelta

import ccxt
import numpy as np

from yasaf.backtest_strategies import (
    BollingerBands,
    MACD,
    RSI,
    Stochastic,
    TrendFollow,
    VolatilityBreakout,
    backtest,
)


def fetch_prices(symbol: str, months: int = 12) -> list[float]:
    """Fetch OHLCV data from Binance."""
    try:
        exchange = ccxt.binance()
        now = datetime.now()
        start = now - timedelta(days=30 * months)
        since = int(start.timestamp() * 1000)

        candles = []
        batch_count = 0

        while since < int(now.timestamp() * 1000):
            batch = exchange.fetch_ohlcv(symbol, "1h", since=since, limit=1000)
            if not batch:
                break
            candles.extend(batch)
            since = batch[-1][0] + 1
            batch_count += 1
            if batch_count % 5 == 0:
                print(f"  Fetched {len(candles)} candles...", end="\r")

        prices = [float(c[4]) for c in candles]
        print(f"  ✓ {symbol}: {len(prices)} candles fetched")
        return prices
    except Exception as e:
        print(f"  ✗ {symbol}: {e}")
        return []


def run_backtest_suite() -> None:
    """Run comprehensive backtest on all assets."""
    assets = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT"]

    print("=" * 120)
    print("PROFESSIONAL BACKTESTING SUITE")
    print("=" * 120)

    all_best = {}

    for symbol in assets:
        print(f"\nFetching {symbol}...")
        prices = fetch_prices(symbol, months=12)

        if not prices or len(prices) < 100:
            print(f"  ✗ Insufficient data for {symbol}\n")
            continue

        print(f"\nBacktesting {symbol} ({len(prices)} candles)...\n")

        # Create all strategy variations
        strategies = [
            RSI(14, 30, 70),
            RSI(14, 25, 75),
            RSI(14, 35, 65),
            BollingerBands(20, 2.0),
            BollingerBands(20, 1.5),
            BollingerBands(20, 2.5),
            MACD(12, 26),
            MACD(5, 35),
            Stochastic(14),
            Stochastic(21),
            TrendFollow(9, 21),
            TrendFollow(12, 26),
            VolatilityBreakout(20),
        ]

        results = []
        for strategy in strategies:
            result = backtest(prices, strategy)
            results.append(result)

        # Display results sorted by Sharpe
        results_sorted = sorted(results, key=lambda x: x["sharpe"], reverse=True)

        print(f"{'Strategy':<35} {'Trades':>8} {'Win%':>8} {'Sharpe':>8} {'Profit%':>10}")
        print("-" * 120)

        for result in results_sorted[:5]:
            name = f"{result['name']} {result['params'][:30]}"
            print(
                f"{name:<35} {result['trades']:>8} {result['win_rate']*100:>7.1f}% "
                f"{result['sharpe']:>8.2f} {result['profit']*100:>9.2f}%"
            )

        best = results_sorted[0]
        all_best[symbol] = best
        print(f"\n→ BEST FOR {symbol}: {best['name']} (Sharpe: {best['sharpe']:.2f})\n")

    # Summary
    print("\n" + "=" * 120)
    print("FINAL RECOMMENDATIONS")
    print("=" * 120 + "\n")

    for symbol, result in all_best.items():
        print(f"{symbol:<12} → {result['name']:<20} | Sharpe: {result['sharpe']:>6.2f} | Win%: {result['win_rate']*100:>5.1f}%")

    # Best overall
    best_overall = max(all_best.items(), key=lambda x: x[1]["sharpe"])
    print(f"\n🏆 OVERALL BEST: {best_overall[0]} using {best_overall[1]['name']}")
    print(f"   Sharpe: {best_overall[1]['sharpe']:.2f} | Win Rate: {best_overall[1]['win_rate']*100:.1f}%")


if __name__ == "__main__":
    run_backtest_suite()
