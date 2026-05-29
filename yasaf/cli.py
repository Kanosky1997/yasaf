from __future__ import annotations

import argparse

from .agent import TradingAgent
from .backtest import run_backtest, run_candle_backtest
from .data import CandleStore, load_candle_csv, load_price_csv
from .market_data import fetch_ohlcv
from .paper import run_paper_trading
from .strategy import EmaRsiStrategy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yasaf", description="Autonomous paper-trading agent.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser("fetch", help="Fetch OHLCV candles through CCXT and store them in SQLite.")
    fetch.add_argument("--exchange", default="binance")
    fetch.add_argument("--symbol", required=True)
    fetch.add_argument("--timeframe", default="1h")
    fetch.add_argument("--limit", type=int, default=200)
    fetch.add_argument("--db", default="data/yasaf.sqlite")

    backtest = subparsers.add_parser("backtest", help="Run a backtest from CSV or SQLite data.")
    backtest.add_argument("--csv", help="CSV file with timestamp and close/OHLCV columns.")
    backtest.add_argument("--db", default="data/yasaf.sqlite", help="SQLite database for fetched candles.")
    backtest.add_argument("--exchange", default="binance")
    backtest.add_argument("--symbol", required=True, help="Ticker symbol to assign to the data.")
    backtest.add_argument("--timeframe", default="1h")
    backtest.add_argument("--strategy", choices=["ma", "ema-rsi"], default="ema-rsi")

    paper = subparsers.add_parser("paper", help="Run paper trading against live CCXT market data.")
    paper.add_argument("--exchange", default="binance")
    paper.add_argument("--symbol", required=True)
    paper.add_argument("--timeframe", default="1m")
    paper.add_argument("--poll-seconds", type=int, default=60)
    paper.add_argument("--iterations", type=int, default=5)

    dashboard = subparsers.add_parser("dashboard", help="Print the Streamlit launch command.")
    dashboard.add_argument("--port", type=int, default=8501)

    live = subparsers.add_parser("live", help="Live trading is intentionally locked.")
    live.add_argument("--i-understand-the-risk", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "fetch":
        candles = fetch_ohlcv(args.exchange, args.symbol, args.timeframe, args.limit)
        saved = CandleStore(args.db).save_candles(args.exchange, candles)
        print(f"Saved {saved} candles to {args.db}")
    elif args.command == "backtest":
        if args.csv:
            if args.strategy == "ema-rsi":
                candles = load_candle_csv(args.csv, args.symbol, args.timeframe)
                result = run_candle_backtest(candles, TradingAgent(strategy=EmaRsiStrategy()))
            else:
                ticks = load_price_csv(args.csv, args.symbol)
                result = run_backtest(ticks)
        else:
            candles = CandleStore(args.db).load_candles(args.exchange, args.symbol, args.timeframe)
            result = run_candle_backtest(candles, TradingAgent(strategy=EmaRsiStrategy()))

        print(f"Final equity: {result.final_equity:,.2f}")
        print(f"Total return: {result.total_return:.2%}")
        print(f"Max drawdown: {result.max_drawdown:.2%}")
        print(f"Orders: {result.orders}")
    elif args.command == "paper":
        def show_order(order: object) -> None:
            print(order)

        agent = run_paper_trading(
            args.exchange,
            args.symbol,
            args.timeframe,
            args.poll_seconds,
            args.iterations,
            agent=TradingAgent(strategy=EmaRsiStrategy()),
            on_order=show_order,
        )
        print(f"Paper equity: {agent.broker.portfolio.cash:,.2f} cash")
        print(f"Orders: {len(agent.broker.fills)}")
    elif args.command == "dashboard":
        print(f"python -m streamlit run yasaf/dashboard.py --server.port {args.port}")
    elif args.command == "live":
        raise SystemExit("Live trading is not implemented. Add broker keys, compliance checks, and explicit approvals first.")


if __name__ == "__main__":
    main()
