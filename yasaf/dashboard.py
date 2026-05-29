from __future__ import annotations

import time
from dataclasses import asdict
from datetime import datetime

from yasaf.agent import TradingAgent
from yasaf.backtest import run_candle_backtest
from yasaf.broker import PaperBroker
from yasaf.data import CandleStore
from yasaf.market_data import fetch_ohlcv
from yasaf.models import Candle, MarketTick, Order, Side, Signal
from yasaf.risk import RiskLimits, RiskManager
from yasaf.strategy import EmaRsiStrategy
from yasaf.strategy_ml import MLAdaptiveStrategy


def _make_agent(
    fast_ema: int,
    slow_ema: int,
    rsi_period: int,
    max_position_fraction: float,
    max_trade_fraction: float,
    min_confidence: float,
    starting_cash: float,
    rsi_buy_max: float = 70.0,
    rsi_sell_min: float = 30.0,
    use_ml_strategy: bool = False,
    broker: PaperBroker | None = None,
    max_position_override: float | None = None,
) -> TradingAgent:
    position_fraction = max_position_override if max_position_override is not None else max_position_fraction
    
    if use_ml_strategy:
        strategy = MLAdaptiveStrategy(
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            rsi_period=rsi_period,
            rsi_buy_max=rsi_buy_max,
            rsi_sell_min=rsi_sell_min,
        )
    else:
        strategy = EmaRsiStrategy(
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            rsi_period=rsi_period,
            rsi_buy_max=rsi_buy_max,
            rsi_sell_min=rsi_sell_min,
        )
    
    return TradingAgent(
        strategy=strategy,
        risk_manager=RiskManager(
            RiskLimits(
                max_position_fraction=position_fraction,
                max_trade_fraction=max_trade_fraction,
                min_confidence=min_confidence,
            )
        ),
        broker=broker or PaperBroker(starting_cash=starting_cash),
    )


def _candles_frame(candles: list[object]) -> list[dict[str, object]]:
    return [asdict(candle) for candle in candles]


def _settings_key(settings: dict[str, object]) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(settings.items()))


def _parse_symbols(raw_symbols: str) -> list[str]:
    symbols: list[str] = []
    for chunk in raw_symbols.replace(";", ",").replace("\n", ",").split(","):
        symbol = chunk.strip().upper()
        if symbol and symbol not in symbols:
            symbols.append(symbol)
    return symbols


def _evaluate_agent_tick(
    agent: TradingAgent,
    tick: MarketTick,
    prices: dict[str, float] | None = None,
) -> tuple[Signal, Order | None]:
    return agent.evaluate_tick(tick, prices)


def _run_live_batch(
    *,
    agent: TradingAgent,
    candles: list[Candle],
    exchange: str,
    symbol: str,
    timeframe: str,
    seen: set[str] | None,
    allow_duplicates: bool,
    force_test_trade: bool = False,
    take_profit_pct: float = 0.0,
    stop_loss_pct: float = 0.0,
    entry_prices: dict[str, float] | None = None,
    latest_prices: dict[str, float] | None = None,
) -> tuple[list[dict[str, object]], int, int]:
    rows: list[dict[str, object]] = []
    skipped = 0
    seen = seen if seen is not None else set()
    entry_prices = entry_prices if entry_prices is not None else {}
    latest_prices = latest_prices if latest_prices is not None else {}

    for candle in candles:
        candle_key = f"{exchange}:{symbol}:{timeframe}:{candle.timestamp.isoformat()}"
        if not allow_duplicates and candle_key in seen:
            skipped += 1
            continue

        seen.add(candle_key)
        position_before = agent.broker.portfolio.positions.get(symbol, 0.0)
        entry_price = entry_prices.get(symbol)
        signal: Signal
        order: Order | None

        if position_before > 0 and entry_price:
            take_profit_price = entry_price * (1 + take_profit_pct / 100)
            stop_loss_price = entry_price * (1 - stop_loss_pct / 100)
            exit_reason = None
            if candle.close >= take_profit_price:
                exit_reason = f"take_profit_{take_profit_pct:.2f}%"
            elif candle.close <= stop_loss_price:
                exit_reason = f"stop_loss_{stop_loss_pct:.2f}%"

            if exit_reason:
                signal = Signal(Side.SELL, 1.0, exit_reason)
                order = Order(
                    timestamp=candle.timestamp,
                    symbol=symbol,
                    side=Side.SELL,
                    quantity=position_before,
                    price=candle.close,
                    reason=exit_reason,
                )
                agent.broker.execute(order)
                entry_prices.pop(symbol, None)
            else:
                signal, order = _evaluate_agent_tick(agent, candle.as_tick(), latest_prices)
        else:
            signal, order = _evaluate_agent_tick(agent, candle.as_tick(), latest_prices)

        if order is not None and order.side is Side.BUY:
            current_position = agent.broker.portfolio.positions.get(symbol, 0.0)
            previous_quantity = max(0.0, current_position - order.quantity)
            previous_entry = entry_prices.get(symbol, order.price)
            if current_position > 0:
                entry_prices[symbol] = (
                    (previous_entry * previous_quantity) + (order.price * order.quantity)
                ) / current_position
        elif order is not None and order.side is Side.SELL and agent.broker.portfolio.positions.get(symbol, 0.0) <= 0:
            entry_prices.pop(symbol, None)

        latest_prices[symbol] = candle.close
        equity = agent.broker.portfolio.equity(latest_prices)
        position = agent.broker.portfolio.positions.get(symbol, 0)
        rows.append(
            {
                "symbol": symbol,
                "timestamp": candle.timestamp,
                "close": candle.close,
                "signal": signal.side.value,
                "confidence": round(signal.confidence, 4),
                "reason": signal.reason,
                "order": "" if order is None else f"{order.side.value} {order.quantity:.8f}",
                "position": position,
                "entry_price": round(entry_prices.get(symbol, 0.0), 2),
                "cash": round(agent.broker.portfolio.cash, 2),
                "equity": round(equity, 2),
            }
        )

    if force_test_trade and rows and not any(row["order"] for row in rows):
        last_candle = candles[-1]
        test_signal = Signal(Side.BUY, 1.0, "paper_test_override_no_strategy_trade")
        quantity = agent.risk_manager.size_order(agent.broker.portfolio, last_candle.as_tick(), test_signal, latest_prices)
        order = None
        if quantity > 0:
            order = Order(
                timestamp=last_candle.timestamp,
                symbol=symbol,
                side=Side.BUY,
                quantity=quantity,
                price=last_candle.close,
                reason=test_signal.reason,
            )
            agent.broker.execute(order)
            entry_prices[symbol] = last_candle.close

        latest_prices[symbol] = last_candle.close
        equity = agent.broker.portfolio.equity(latest_prices)
        rows.append(
            {
                "symbol": symbol,
                "timestamp": last_candle.timestamp,
                "close": last_candle.close,
                "signal": test_signal.side.value,
                "confidence": test_signal.confidence,
                "reason": test_signal.reason,
                "order": "" if order is None else f"{order.side.value} {order.quantity:.8f}",
                "position": agent.broker.portfolio.positions.get(symbol, 0),
                "entry_price": round(entry_prices.get(symbol, 0.0), 2),
                "cash": round(agent.broker.portfolio.cash, 2),
                "equity": round(equity, 2),
            }
        )

    return rows, len(rows), skipped


def _build_shared_agents(
    symbols: list[str],
    agent_settings: dict[str, object],
) -> tuple[PaperBroker, dict[str, TradingAgent]]:
    broker = PaperBroker(starting_cash=float(agent_settings["starting_cash"]))
    per_asset_position = min(float(agent_settings["max_position_fraction"]), 1 / max(1, len(symbols)))
    agents = {
        symbol: _make_agent(**agent_settings, broker=broker, max_position_override=per_asset_position)
        for symbol in symbols
    }
    return broker, agents


def _run_multi_asset_cycle(
    *,
    exchange: str,
    symbols: list[str],
    timeframe: str,
    limit: int,
    agents: dict[str, TradingAgent],
    seen: set[str],
    entry_prices: dict[str, float],
    latest_prices: dict[str, float],
    take_profit_pct: float,
    stop_loss_pct: float,
    save_live: bool,
    store: CandleStore,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for symbol in symbols:
        try:
            candles = fetch_ohlcv(exchange, symbol, timeframe, int(limit))
        except Exception as exc:  # pragma: no cover - external exchange behavior
            errors.append({"symbol": symbol, "error": str(exc)})
            continue

        if not candles:
            errors.append({"symbol": symbol, "error": "No candles returned"})
            continue

        if save_live:
            store.save_candles(exchange, candles)

        latest_prices[symbol] = candles[-1].close
        agent = agents[symbol]
        asset_rows, _, _ = _run_live_batch(
            agent=agent,
            candles=candles,
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            seen=seen,
            allow_duplicates=False,
            force_test_trade=False,
            take_profit_pct=take_profit_pct,
            stop_loss_pct=stop_loss_pct,
            entry_prices=entry_prices,
            latest_prices=latest_prices,
        )
        rows.extend(asset_rows)

    return rows, errors


def _portfolio_pnl(
    *,
    broker: PaperBroker,
    starting_cash: float,
    latest_prices: dict[str, float],
    entry_prices: dict[str, float],
) -> dict[str, float]:
    equity = broker.portfolio.equity(latest_prices)
    invested = sum(
        quantity * latest_prices.get(symbol, 0.0)
        for symbol, quantity in broker.portfolio.positions.items()
    )
    unrealized = sum(
        (latest_prices.get(symbol, 0.0) - entry_prices.get(symbol, latest_prices.get(symbol, 0.0))) * quantity
        for symbol, quantity in broker.portfolio.positions.items()
    )
    total_pnl = equity - starting_cash
    realized = total_pnl - unrealized
    return {
        "equity": equity,
        "invested": invested,
        "unrealized": unrealized,
        "realized": realized,
        "total_pnl": total_pnl,
        "return_pct": (total_pnl / starting_cash * 100) if starting_cash else 0.0,
    }


def _close_paper_position(
    *,
    broker: PaperBroker,
    symbol: str,
    price: float,
    reason: str,
) -> Order | None:
    quantity = broker.portfolio.positions.get(symbol, 0.0)
    if quantity <= 0 or price <= 0:
        return None

    order = Order(
        timestamp=datetime.now(),
        symbol=symbol,
        side=Side.SELL,
        quantity=quantity,
        price=price,
        reason=reason,
    )
    broker.execute(order)
    return order


def main() -> None:
    try:
        import streamlit as st  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Streamlit is not installed. Run: python -m pip install -e .") from exc

    st.set_page_config(page_title="Yasaf Trading Agent", layout="wide")
    st.title("Yasaf Trading Agent")

    with st.sidebar:
        st.subheader("Market")
        db_path = st.text_input("SQLite DB", "data/yasaf.sqlite")
        exchange = st.text_input("Exchange", "kraken")
        symbol = st.text_input("Symbol", "BTC/USD")
        raw_symbols = st.text_area(
            "Multi-asset watchlist",
            "BTC/USD\nETH/USD\nSOL/USD\nXRP/USD\nADA/USD",
            height=120,
        )
        timeframe = st.selectbox("Timeframe", ["1m", "5m", "15m", "1h", "4h", "1d"], index=3)
        fetch_limit = st.number_input("Fetch limit", 10, 1000, 200, step=10)
        live_test_limit = st.number_input("Live test candles", 1, 200, 50, step=1)

        st.subheader("Strategy")
        fast_ema = st.number_input("Fast EMA", 2, 100, 12)
        slow_ema = st.number_input("Slow EMA", 3, 300, 26)
        rsi_period = st.number_input("RSI period", 2, 100, 14)
        use_ml_strategy = st.toggle("ML Adaptive Strategy", value=True)
        test_mode = st.toggle("Aggressive paper test mode", value=False)

        st.subheader("Risk")
        starting_cash = st.number_input("Starting cash", 500.0, 10_000_000.0, 500.0, step=100.0)
        take_profit_pct = st.number_input("Take Profit (%)", 0.1, 100.0, 3.0, step=0.1)
        stop_loss_pct = st.number_input("Stop Loss (%)", 0.1, 100.0, 1.5, step=0.1)
        live_interval_seconds = st.number_input("Live loop interval (sec)", 5, 3600, 30, step=5)
        max_position_fraction = st.slider("Max position", 0.01, 1.0, 0.25, 0.01)
        max_trade_fraction = st.slider("Max trade", 0.01, 0.5, 0.05, 0.01)
        min_confidence = st.slider("Min confidence", 0.0, 1.0, 0.05, 0.01)

    store = CandleStore(db_path)
    candles = store.load_candles(exchange, symbol, timeframe)

    agent_settings = {
        "fast_ema": int(fast_ema),
        "slow_ema": int(slow_ema),
        "rsi_period": int(rsi_period),
        "max_position_fraction": float(max_position_fraction),
        "max_trade_fraction": float(max_trade_fraction),
        "min_confidence": float(min_confidence),
        "starting_cash": float(starting_cash),
        "rsi_buy_max": 101.0 if test_mode else 70.0,
        "rsi_sell_min": 99.0 if test_mode else 30.0,
        "use_ml_strategy": use_ml_strategy,
    }
    exit_settings = {
        "take_profit_pct": float(take_profit_pct),
        "stop_loss_pct": float(stop_loss_pct),
    }
    multi_symbols = _parse_symbols(raw_symbols)

    overview, data_tab, backtest_tab, paper_tab, live_test_tab, multi_asset_tab, live_tab = st.tabs(
        [
            "Cockpit",
            "Data",
            "Backtest",
            "Paper trading",
            "Live market test",
            "Multi-asset simulation",
            "Live readiness",
        ]
    )

    with overview:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Exchange", exchange)
        col2.metric("Symbol", symbol)
        col3.metric("Timeframe", timeframe)
        col4.metric("Candles", len(candles))

        if candles:
            latest = candles[-1]
            metric_cols = st.columns(4)
            metric_cols[0].metric("Last close", f"{latest.close:,.2f}")
            metric_cols[1].metric("Volume", f"{latest.volume:,.2f}")
            metric_cols[2].metric("From", candles[0].timestamp.strftime("%Y-%m-%d %H:%M"))
            metric_cols[3].metric("To", latest.timestamp.strftime("%Y-%m-%d %H:%M"))
            st.line_chart({"close": [candle.close for candle in candles]})
        else:
            st.info("Fetch market data from the Data tab to activate the agent.")

    with data_tab:
        st.subheader("Market data")
        left, right = st.columns([1, 2])
        with left:
            if st.button("Fetch with CCXT", type="primary"):
                with st.spinner("Fetching candles through CCXT..."):
                    fetched = fetch_ohlcv(exchange, symbol, timeframe, int(fetch_limit))
                    saved = store.save_candles(exchange, fetched)
                st.success(f"Saved {saved} candles to {db_path}")
                st.rerun()
        with right:
            st.caption("Stored candles")
            st.dataframe(_candles_frame(candles[-50:]), use_container_width=True, hide_index=True)

    with backtest_tab:
        st.subheader("Historical simulation")
        if not candles:
            st.warning("No candles available. Fetch data first.")
        elif st.button("Run backtest", type="primary"):
            agent = _make_agent(**agent_settings)
            result = run_candle_backtest(candles, agent)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Final equity", f"{result.final_equity:,.2f}")
            col2.metric("Total return", f"{result.total_return:.2%}")
            col3.metric("Max drawdown", f"{result.max_drawdown:.2%}")
            col4.metric("Orders", result.orders)

            st.line_chart({"equity": [point[1] for point in result.equity_curve]})
            st.dataframe(
                [
                    {
                        "timestamp": fill.order.timestamp,
                        "side": fill.order.side.value,
                        "quantity": round(fill.order.quantity, 8),
                        "price": fill.order.price,
                        "reason": fill.order.reason,
                        "commission": fill.commission,
                    }
                    for fill in agent.broker.fills
                ],
                use_container_width=True,
                hide_index=True,
            )

    with paper_tab:
        st.subheader("Paper trading host")
        if "paper_agent" not in st.session_state:
            st.session_state.paper_agent = _make_agent(**agent_settings)
            st.session_state.paper_log = []

        controls = st.columns(3)
        if controls[0].button("Reset paper agent"):
            st.session_state.paper_agent = _make_agent(**agent_settings)
            st.session_state.paper_log = []
            st.rerun()

        if controls[1].button("Run next stored candle", disabled=not candles):
            index = len(st.session_state.paper_log)
            if index < len(candles):
                order = st.session_state.paper_agent.on_tick(candles[index].as_tick())
                equity = st.session_state.paper_agent.broker.portfolio.equity({symbol: candles[index].close})
                st.session_state.paper_log.append(
                    {
                        "timestamp": candles[index].timestamp,
                        "close": candles[index].close,
                        "order": "" if order is None else f"{order.side.value} {order.quantity:.8f}",
                        "equity": equity,
                    }
                )
                st.rerun()

        if controls[2].button("Run all stored candles", disabled=not candles):
            start = len(st.session_state.paper_log)
            for candle in candles[start:]:
                order = st.session_state.paper_agent.on_tick(candle.as_tick())
                equity = st.session_state.paper_agent.broker.portfolio.equity({symbol: candle.close})
                st.session_state.paper_log.append(
                    {
                        "timestamp": candle.timestamp,
                        "close": candle.close,
                        "order": "" if order is None else f"{order.side.value} {order.quantity:.8f}",
                        "equity": equity,
                    }
                )
            st.rerun()

        portfolio = st.session_state.paper_agent.broker.portfolio
        latest_price = candles[-1].close if candles else 0.0
        paper_equity = portfolio.equity({symbol: latest_price})
        col1, col2, col3 = st.columns(3)
        col1.metric("Cash", f"{portfolio.cash:,.2f}")
        col2.metric("Equity", f"{paper_equity:,.2f}")
        col3.metric("Orders", len(st.session_state.paper_agent.broker.fills))

        st.dataframe(st.session_state.paper_log, use_container_width=True, hide_index=True)

    with live_test_tab:
        st.subheader("Manual live market test")
        st.caption("Fetch recent live candles with CCXT, then run the paper agent manually. No real order is sent.")
        if test_mode:
            st.warning("Aggressive paper test mode is enabled. This is only to force more simulated trade actions.")
        force_test_trade = st.checkbox(
            "Force one paper test trade if strategy stays HOLD",
            value=True,
            help="Paper-only override to validate the trade execution pipeline when live conditions do not trigger EMA/RSI.",
        )

        live_key = _settings_key(
            {"exchange": exchange, "symbol": symbol, "timeframe": timeframe, **agent_settings, **exit_settings}
        )
        if st.session_state.get("live_agent_key") != live_key:
            st.session_state.live_agent = _make_agent(**agent_settings)
            st.session_state.live_agent_key = live_key
            st.session_state.live_seen_candles = set()
            st.session_state.live_log = []
            st.session_state.live_status = None
            st.session_state.live_entry_prices = {}
            st.session_state.live_running = False
        st.session_state.setdefault("live_entry_prices", {})
        st.session_state.setdefault("live_running", False)
        st.session_state.setdefault("live_seen_candles", set())
        st.session_state.setdefault("live_log", [])
        st.session_state.setdefault("live_status", None)

        live_controls = st.columns(5)
        save_live = live_controls[0].checkbox("Save fetched candles", value=True)
        st.caption(
            f"Required exits configured: Take Profit {take_profit_pct:.2f}% | Stop Loss {stop_loss_pct:.2f}% | "
            f"Starting capital ${starting_cash:,.2f}"
        )

        if live_controls[1].button("Fetch live + run agent", type="primary"):
            with st.spinner("Fetching live market data and running paper decisions..."):
                live_candles = fetch_ohlcv(exchange, symbol, timeframe, int(live_test_limit))
                if save_live:
                    store.save_candles(exchange, live_candles)

                rows, processed, skipped = _run_live_batch(
                    agent=st.session_state.live_agent,
                    candles=live_candles,
                    exchange=exchange,
                    symbol=symbol,
                    timeframe=timeframe,
                    seen=st.session_state.live_seen_candles,
                    allow_duplicates=False,
                    force_test_trade=force_test_trade,
                    take_profit_pct=exit_settings["take_profit_pct"],
                    stop_loss_pct=exit_settings["stop_loss_pct"],
                    entry_prices=st.session_state.live_entry_prices,
                )
                st.session_state.live_log.extend(rows)
                st.session_state.live_status = {
                    "fetched": len(live_candles),
                    "processed": processed,
                    "skipped": skipped,
                }
            st.rerun()

        if live_controls[2].button("Run fresh live batch"):
            with st.spinner("Resetting paper agent and testing the latest live batch..."):
                live_candles = fetch_ohlcv(exchange, symbol, timeframe, int(live_test_limit))
                if save_live:
                    store.save_candles(exchange, live_candles)
                st.session_state.live_agent = _make_agent(**agent_settings)
                st.session_state.live_seen_candles = set()
                st.session_state.live_log = []
                rows, processed, skipped = _run_live_batch(
                    agent=st.session_state.live_agent,
                    candles=live_candles,
                    exchange=exchange,
                    symbol=symbol,
                    timeframe=timeframe,
                    seen=st.session_state.live_seen_candles,
                    allow_duplicates=True,
                    force_test_trade=force_test_trade,
                    take_profit_pct=exit_settings["take_profit_pct"],
                    stop_loss_pct=exit_settings["stop_loss_pct"],
                    entry_prices=st.session_state.live_entry_prices,
                )
                st.session_state.live_log.extend(rows)
                st.session_state.live_status = {
                    "fetched": len(live_candles),
                    "processed": processed,
                    "skipped": skipped,
                }
            st.rerun()

        if live_controls[3].button("Reset agent"):
            st.session_state.live_agent = _make_agent(**agent_settings)
            st.session_state.live_seen_candles = set()
            st.session_state.live_log = []
            st.session_state.live_status = None
            st.session_state.live_entry_prices = {}
            st.session_state.live_running = False
            st.rerun()

        if live_controls[4].button("Clear log"):
            st.session_state.live_log = []
            st.session_state.live_seen_candles = set()
            st.session_state.live_status = None
            st.rerun()

        run_controls = st.columns(2)
        if run_controls[0].button("Start continuous simulation", disabled=st.session_state.get("live_running", False)):
            st.session_state.live_running = True
            st.rerun()

        if run_controls[1].button("Stop continuous simulation", disabled=not st.session_state.get("live_running", False)):
            st.session_state.live_running = False
            st.rerun()

        if st.session_state.get("live_running"):
            with st.spinner("Continuous simulation cycle running..."):
                live_candles = fetch_ohlcv(exchange, symbol, timeframe, int(live_test_limit))
                if save_live:
                    store.save_candles(exchange, live_candles)
                rows, processed, skipped = _run_live_batch(
                    agent=st.session_state.live_agent,
                    candles=live_candles,
                    exchange=exchange,
                    symbol=symbol,
                    timeframe=timeframe,
                    seen=st.session_state.live_seen_candles,
                    allow_duplicates=False,
                    force_test_trade=False,
                    take_profit_pct=exit_settings["take_profit_pct"],
                    stop_loss_pct=exit_settings["stop_loss_pct"],
                    entry_prices=st.session_state.live_entry_prices,
                )
                st.session_state.live_log.extend(rows)
                st.session_state.live_status = {
                    "fetched": len(live_candles),
                    "processed": processed,
                    "skipped": skipped,
                }

        live_agent = st.session_state.live_agent
        live_portfolio = live_agent.broker.portfolio
        latest_live_price = st.session_state.live_log[-1]["close"] if st.session_state.live_log else 0.0
        single_prices = {symbol: float(latest_live_price)}
        live_pnl = _portfolio_pnl(
            broker=live_agent.broker,
            starting_cash=float(starting_cash),
            latest_prices=single_prices,
            entry_prices=st.session_state.live_entry_prices,
        )
        live_cols = st.columns(6)
        live_cols[0].metric("Paper cash", f"{live_portfolio.cash:,.2f}")
        live_cols[1].metric("Paper equity", f"{live_pnl['equity']:,.2f}")
        live_cols[2].metric("Position", live_portfolio.positions.get(symbol, 0))
        live_cols[3].metric("Entry price", f"{st.session_state.live_entry_prices.get(symbol, 0.0):,.2f}")
        live_cols[4].metric("P&L", f"{live_pnl['total_pnl']:,.2f}", f"{live_pnl['return_pct']:.2f}%")
        live_cols[5].metric("Loop", "RUNNING" if st.session_state.live_running else "STOPPED")

        close_single_cols = st.columns([1, 3])
        if close_single_cols[0].button("Close current position", disabled=live_portfolio.positions.get(symbol, 0.0) <= 0):
            order = _close_paper_position(
                broker=live_agent.broker,
                symbol=symbol,
                price=float(latest_live_price),
                reason="manual_close",
            )
            if order is not None:
                st.session_state.live_entry_prices.pop(symbol, None)
                st.session_state.live_log.append(
                    {
                        "symbol": symbol,
                        "timestamp": order.timestamp,
                        "close": order.price,
                        "signal": "SELL",
                        "confidence": 1.0,
                        "reason": "manual_close",
                        "order": f"SELL {order.quantity:.8f}",
                        "position": live_agent.broker.portfolio.positions.get(symbol, 0.0),
                        "entry_price": 0.0,
                        "cash": round(live_agent.broker.portfolio.cash, 2),
                        "equity": round(live_agent.broker.portfolio.equity(single_prices), 2),
                    }
                )
            st.rerun()
        close_single_cols[1].caption("Manual close sells the full paper position at the last observed live price.")

        if st.session_state.get("live_status"):
            status = st.session_state.live_status
            if status["processed"] == 0:
                st.warning(
                    f"Fetched {status['fetched']} candles, but processed 0 because all were already tested. "
                    "Wait for a new market candle, or click Clear log / Reset live test agent before rerunning."
                )
            else:
                st.success(
                    f"Fetched {status['fetched']} candles, processed {status['processed']}, skipped {status['skipped']} duplicates."
                )

        if st.session_state.live_log:
            st.line_chart(
                {
                    "equity": [row["equity"] for row in st.session_state.live_log],
                    "pnl": [row["equity"] - float(starting_cash) for row in st.session_state.live_log],
                }
            )
            st.dataframe(st.session_state.live_log[-200:], use_container_width=True, hide_index=True)
            trade_rows = [row for row in st.session_state.live_log if row["order"]]
            if trade_rows:
                st.subheader("Simulated trade actions")
                st.dataframe(trade_rows[-50:], use_container_width=True, hide_index=True)
            else:
                st.info(
                    "The agent processed market candles but produced no paper order. "
                    "For testing mechanics, enable Aggressive paper test mode in the sidebar, then click Run fresh live batch."
                )
        else:
            st.info("Click 'Fetch live + run agent' to manually test the agent on current market data.")

        if st.session_state.live_running:
            time.sleep(int(live_interval_seconds))
            st.rerun()

    with multi_asset_tab:
        st.subheader("Multi-asset continuous simulation")
        st.caption(
            "One shared paper broker, one independent strategy agent per asset, and mandatory TP/SL exits per position."
        )

        if not multi_symbols:
            st.warning("Add at least one symbol to the Multi-asset watchlist in the sidebar.")
        else:
            per_asset_cap = starting_cash / len(multi_symbols)
            st.info(
                f"{len(multi_symbols)} assets configured. Initial theoretical capital slice: "
                f"${per_asset_cap:,.2f} per asset. Actual orders remain controlled by signals and risk limits."
            )

        multi_key = _settings_key(
            {
                "exchange": exchange,
                "symbols": ",".join(multi_symbols),
                "timeframe": timeframe,
                **agent_settings,
                **exit_settings,
            }
        )
        if st.session_state.get("multi_key") != multi_key:
            broker, agents = _build_shared_agents(multi_symbols, agent_settings)
            st.session_state.multi_key = multi_key
            st.session_state.multi_broker = broker
            st.session_state.multi_agents = agents
            st.session_state.multi_seen = set()
            st.session_state.multi_entries = {}
            st.session_state.multi_latest_prices = {}
            st.session_state.multi_log = []
            st.session_state.multi_errors = []
            st.session_state.multi_running = False

        st.session_state.setdefault("multi_running", False)
        st.session_state.setdefault("multi_log", [])
        st.session_state.setdefault("multi_errors", [])
        st.session_state.setdefault("multi_latest_prices", {})
        st.session_state.setdefault("multi_entries", {})
        st.session_state.setdefault("multi_seen", set())

        multi_controls = st.columns(4)
        multi_save = multi_controls[0].checkbox("Save multi-asset candles", value=True)

        if multi_controls[1].button("Run one multi-asset cycle", type="primary", disabled=not multi_symbols):
            rows, errors = _run_multi_asset_cycle(
                exchange=exchange,
                symbols=multi_symbols,
                timeframe=timeframe,
                limit=int(live_test_limit),
                agents=st.session_state.multi_agents,
                seen=st.session_state.multi_seen,
                entry_prices=st.session_state.multi_entries,
                latest_prices=st.session_state.multi_latest_prices,
                take_profit_pct=exit_settings["take_profit_pct"],
                stop_loss_pct=exit_settings["stop_loss_pct"],
                save_live=multi_save,
                store=store,
            )
            st.session_state.multi_log.extend(rows)
            st.session_state.multi_errors = errors
            st.rerun()

        if multi_controls[2].button("Start multi-asset loop", disabled=not multi_symbols or st.session_state.multi_running):
            st.session_state.multi_running = True
            st.rerun()

        if multi_controls[3].button("Stop multi-asset loop", disabled=not st.session_state.multi_running):
            st.session_state.multi_running = False
            st.rerun()

        reset_col, clear_col = st.columns(2)
        if reset_col.button("Reset multi-asset portfolio"):
            broker, agents = _build_shared_agents(multi_symbols, agent_settings)
            st.session_state.multi_broker = broker
            st.session_state.multi_agents = agents
            st.session_state.multi_seen = set()
            st.session_state.multi_entries = {}
            st.session_state.multi_latest_prices = {}
            st.session_state.multi_log = []
            st.session_state.multi_errors = []
            st.session_state.multi_running = False
            st.rerun()

        if clear_col.button("Clear multi-asset log"):
            st.session_state.multi_log = []
            st.session_state.multi_errors = []
            st.rerun()

        if st.session_state.multi_running and multi_symbols:
            rows, errors = _run_multi_asset_cycle(
                exchange=exchange,
                symbols=multi_symbols,
                timeframe=timeframe,
                limit=int(live_test_limit),
                agents=st.session_state.multi_agents,
                seen=st.session_state.multi_seen,
                entry_prices=st.session_state.multi_entries,
                latest_prices=st.session_state.multi_latest_prices,
                take_profit_pct=exit_settings["take_profit_pct"],
                stop_loss_pct=exit_settings["stop_loss_pct"],
                save_live=multi_save,
                store=store,
            )
            st.session_state.multi_log.extend(rows)
            st.session_state.multi_errors = errors

        broker = st.session_state.multi_broker
        latest_prices = st.session_state.multi_latest_prices
        multi_pnl = _portfolio_pnl(
            broker=broker,
            starting_cash=float(starting_cash),
            latest_prices=latest_prices,
            entry_prices=st.session_state.multi_entries,
        )
        equity = multi_pnl["equity"]
        invested = multi_pnl["invested"]
        summary = st.columns(7)
        summary[0].metric("Capital", f"${starting_cash:,.2f}")
        summary[1].metric("Cash", f"${broker.portfolio.cash:,.2f}")
        summary[2].metric("Equity", f"${equity:,.2f}")
        summary[3].metric("Invested", f"${invested:,.2f}")
        summary[4].metric("Total P&L", f"${multi_pnl['total_pnl']:,.2f}", f"{multi_pnl['return_pct']:.2f}%")
        summary[5].metric("Unrealized", f"${multi_pnl['unrealized']:,.2f}")
        summary[6].metric("Loop", "RUNNING" if st.session_state.multi_running else "STOPPED")

        allocation_rows = []
        for asset in multi_symbols:
            quantity = broker.portfolio.positions.get(asset, 0.0)
            price = latest_prices.get(asset, 0.0)
            value = quantity * price
            entry_price = st.session_state.multi_entries.get(asset, 0.0)
            unrealized = (price - entry_price) * quantity if quantity > 0 and entry_price else 0.0
            allocation_rows.append(
                {
                    "asset": asset,
                    "last_price": round(price, 6),
                    "quantity": round(quantity, 8),
                    "market_value": round(value, 2),
                    "allocation_pct": round((value / equity * 100), 2) if equity else 0.0,
                    "entry_price": round(entry_price, 6),
                    "unrealized_pnl": round(unrealized, 2),
                }
            )

        st.subheader("Portfolio allocation")
        st.dataframe(allocation_rows, use_container_width=True, hide_index=True)
        if allocation_rows:
            st.bar_chart({row["asset"]: row["market_value"] for row in allocation_rows})

        open_positions = [row for row in allocation_rows if row["quantity"] > 0]
        st.subheader("Manual position controls")
        if open_positions:
            selected_close_symbol = st.selectbox(
                "Position to close",
                [row["asset"] for row in open_positions],
                key="multi_close_symbol",
            )
            close_cols = st.columns([1, 3])
            if close_cols[0].button("Close selected position now"):
                price = latest_prices.get(selected_close_symbol, 0.0)
                order = _close_paper_position(
                    broker=broker,
                    symbol=selected_close_symbol,
                    price=price,
                    reason="manual_close",
                )
                if order is not None:
                    st.session_state.multi_entries.pop(selected_close_symbol, None)
                    equity_after = broker.portfolio.equity(latest_prices)
                    st.session_state.multi_log.append(
                        {
                            "symbol": selected_close_symbol,
                            "timestamp": order.timestamp,
                            "close": order.price,
                            "signal": "SELL",
                            "confidence": 1.0,
                            "reason": "manual_close",
                            "order": f"SELL {order.quantity:.8f}",
                            "position": broker.portfolio.positions.get(selected_close_symbol, 0.0),
                            "entry_price": 0.0,
                            "cash": round(broker.portfolio.cash, 2),
                            "equity": round(equity_after, 2),
                        }
                    )
                st.rerun()
            close_cols[1].caption("Manual close exits the full paper position at the last observed price for that asset.")
        else:
            st.info("No open paper position to close manually.")

        if st.session_state.multi_log:
            latest_by_asset: dict[str, dict[str, object]] = {}
            for row in st.session_state.multi_log:
                latest_by_asset[str(row["symbol"])] = row

            analysis_rows = [latest_by_asset[symbol] for symbol in multi_symbols if symbol in latest_by_asset]
            trade_rows = [row for row in st.session_state.multi_log if row["order"]]
            buy_count = sum(1 for row in analysis_rows if row["signal"] == "BUY")
            sell_count = sum(1 for row in analysis_rows if row["signal"] == "SELL")
            hold_count = sum(1 for row in analysis_rows if row["signal"] == "HOLD")

            decision_cols = st.columns(5)
            decision_cols[0].metric("Analyzed assets", len(analysis_rows))
            decision_cols[1].metric("BUY signals", buy_count)
            decision_cols[2].metric("SELL signals", sell_count)
            decision_cols[3].metric("HOLD signals", hold_count)
            decision_cols[4].metric("Paper trades", len(trade_rows))

            st.subheader("Latest analysis decisions")
            st.dataframe(analysis_rows, use_container_width=True, hide_index=True)

            st.subheader("P&L evolution")
            st.line_chart(
                {
                    "equity": [row["equity"] for row in st.session_state.multi_log],
                    "pnl": [row["equity"] - float(starting_cash) for row in st.session_state.multi_log],
                }
            )

            st.subheader("Simulated trade actions")
            if trade_rows:
                st.dataframe(trade_rows[-100:], use_container_width=True, hide_index=True)
            else:
                st.info("No simulated order yet. The assets may be analyzed as HOLD until EMA/RSI or TP/SL conditions trigger.")
        else:
            st.info("Run one multi-asset cycle to see the first analysis table.")

        if st.session_state.multi_errors:
            st.subheader("Unavailable assets")
            st.dataframe(st.session_state.multi_errors, use_container_width=True, hide_index=True)

        if st.session_state.multi_running:
            time.sleep(int(live_interval_seconds))
            st.rerun()

    with live_tab:
        st.subheader("Live trading gate")
        st.error("Live trading is locked by design.")
        st.write(
            "Before real capital, add API key isolation, exchange permissions, kill-switches, "
            "position reconciliation, audit logs, max daily loss, manual approval, and deployment monitoring."
        )
        st.code("python -m yasaf.cli live", language="powershell")


if __name__ == "__main__":
    main()
