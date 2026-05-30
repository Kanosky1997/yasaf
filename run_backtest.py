#!/usr/bin/env python3
"""Download OHLCV data and run comprehensive backtesting suite."""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import ccxt

from yasaf.backtest_suite import (
    BacktestResult,
    BollingerBandsStrategy,
    MACDStrategy,
    RSIPureStrategy,
    StochasticStrategy,
    StrategyTester,
    TrendFollowingStrategy,
    VolatilityBreakoutStrategy,
)


def fetch_ohlcv_for_backtest(
    exchange_name: str = "binance",
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    months: int = 12,
) -> list[float]:
    """Fetch 12 months of OHLCV data for backtesting."""
    try:
        exchange = getattr(ccxt, exchange_name.lower())()
    except AttributeError:
        print(f"Exchange {exchange_name} not found in CCXT")
        return []

    now = datetime.now()
    start_date = now - timedelta(days=30 * months)
    since = int(start_date.timestamp() * 1000)

    all_candles = []
    limit = 1000

    print(f"Fetching {symbol} {timeframe} data from {start_date.date()}...")

    while since < int(now.timestamp() * 1000):
        try:
            candles = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
            if not candles:
                break
            all_candles.extend(candles)
            since = candles[-1][0] + 1
            print(f"  Fetched {len(all_candles)} candles...")
        except Exception as e:
            print(f"  Error: {e}. Stopping fetch.")
            break

    # Extract close prices
    prices = [float(candle[4]) for candle in all_candles]
    print(f"✓ Total candles: {len(prices)}")
    return prices


def run_backtest_suite(prices: list[float], asset: str) -> list[BacktestResult]:
    """Run all strategies on price data."""
    results = []

    strategies = [
        ("RSI_14_30_70", RSIPureStrategy(14, 30, 70)),
        ("RSI_14_25_75", RSIPureStrategy(14, 25, 75)),
        ("RSI_14_35_65", RSIPureStrategy(14, 35, 65)),
        ("BB_20_2.0", BollingerBandsStrategy(20, 2.0)),
        ("BB_20_1.5", BollingerBandsStrategy(20, 1.5)),
        ("Stochastic_14", StochasticStrategy(14, 3)),
        ("Stochastic_21", StochasticStrategy(21, 3)),
        ("MACD_12_26_9", MACDStrategy(12, 26, 9)),
        ("TrendFollow_9_21", TrendFollowingStrategy(9, 21)),
        ("TrendFollow_12_26", TrendFollowingStrategy(12, 26)),
        ("VolBreakout_20", VolatilityBreakoutStrategy(20)),
    ]

    print(f"\nBacktesting {len(strategies)} strategies on {asset}...\n")

    for name, strategy in strategies:
        tester = StrategyTester(name, strategy.evaluate)
        result = tester.test(prices)
        result.asset = asset
        results.append(result)

        print(
            f"{name:20} | Win%: {result.win_rate*100:5.1f}% | "
            f"Sharpe: {result.sharpe_ratio:6.2f} | DD: {result.max_drawdown:6.2f} | "
            f"Trades: {result.trades:3d}"
        )

    return results


def main() -> None:
    """Main backtesting pipeline."""
    assets = [
        ("binance", "BTC/USDT"),
        ("binance", "ETH/USDT"),
        ("binance", "SOL/USDT"),
        ("binance", "XRP/USDT"),
    ]

    all_results: dict[str, list[BacktestResult]] = {}

    for exchange, symbol in assets:
        prices = fetch_ohlcv_for_backtest(exchange, symbol, "1h", months=12)
        if prices:
            results = run_backtest_suite(prices, symbol)
            all_results[symbol] = results

    # Score and rank
    print("\n" + "=" * 100)
    print("BEST STRATEGIES BY ASSET")
    print("=" * 100)

    best_global: dict[str, BacktestResult] = {}

    for asset, results in all_results.items():
        # Sort by Sharpe ratio
        ranked = sorted(results, key=lambda r: r.sharpe_ratio, reverse=True)
        print(f"\n{asset}:")
        for i, r in enumerate(ranked[:3], 1):
            print(
                f"  #{i}: {r.strategy_name:20} | Sharpe: {r.sharpe_ratio:6.2f} | "
                f"Win%: {r.win_rate*100:5.1f}% | MaxDD: {r.max_drawdown:6.2f}"
            )
        best_global[asset] = ranked[0]

    # Find overall best
    print("\n" + "=" * 100)
    print("OVERALL BEST STRATEGY PER ASSET")
    print("=" * 100)

    for asset, result in best_global.items():
        print(f"{asset:12} → {result.strategy_name:20} (Sharpe: {result.sharpe_ratio:6.2f})")

    # Save results
    with open("backtest_results.json", "w") as f:
        json.dump(
            {
                asset: {
                    "strategy": best_global[asset].strategy_name,
                    "sharpe": best_global[asset].sharpe_ratio,
                    "win_rate": best_global[asset].win_rate,
                    "max_drawdown": best_global[asset].max_drawdown,
                    "trades": best_global[asset].trades,
                }
                for asset in best_global
            },
            f,
            indent=2,
        )
    print("\n✓ Results saved to backtest_results.json")


if __name__ == "__main__":
    main()
