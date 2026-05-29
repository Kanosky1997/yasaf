from __future__ import annotations

from dataclasses import dataclass

from .agent import TradingAgent
from .models import Candle, MarketTick


@dataclass(frozen=True)
class BacktestResult:
    final_equity: float
    total_return: float
    max_drawdown: float
    orders: int
    equity_curve: list[tuple[str, float]]


def run_backtest(ticks: list[MarketTick], agent: TradingAgent | None = None) -> BacktestResult:
    if not ticks:
        raise ValueError("Cannot backtest an empty price series.")

    agent = agent or TradingAgent()
    starting_equity = agent.broker.portfolio.cash
    peak_equity = starting_equity
    max_drawdown = 0.0
    last_prices: dict[str, float] = {}
    equity_curve: list[tuple[str, float]] = []

    for tick in ticks:
        last_prices[tick.symbol] = tick.close
        agent.on_tick(tick)
        equity = agent.broker.portfolio.equity(last_prices)
        equity_curve.append((tick.timestamp.isoformat(), equity))
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0:
            max_drawdown = max(max_drawdown, (peak_equity - equity) / peak_equity)

    final_equity = agent.broker.portfolio.equity(last_prices)
    return BacktestResult(
        final_equity=final_equity,
        total_return=(final_equity - starting_equity) / starting_equity,
        max_drawdown=max_drawdown,
        orders=len(agent.broker.fills),
        equity_curve=equity_curve,
    )


def run_candle_backtest(candles: list[Candle], agent: TradingAgent | None = None) -> BacktestResult:
    return run_backtest([candle.as_tick() for candle in candles], agent)
