from __future__ import annotations

from .broker import PaperBroker
from .models import MarketTick, Order, Side, Signal
from .risk import RiskManager
from .strategy import MovingAverageCrossoverStrategy


class TradingAgent:
    def __init__(
        self,
        strategy: MovingAverageCrossoverStrategy | None = None,
        risk_manager: RiskManager | None = None,
        broker: PaperBroker | None = None,
    ) -> None:
        self.strategy = strategy or MovingAverageCrossoverStrategy()
        self.risk_manager = risk_manager or RiskManager()
        self.broker = broker or PaperBroker()

    def evaluate_tick(self, tick: MarketTick, prices: dict[str, float] | None = None) -> tuple[Signal, Order | None]:
        signal = self.strategy.on_tick(tick)
        quantity = self.risk_manager.size_order(self.broker.portfolio, tick, signal, prices)
        if quantity <= 0 or signal.side is Side.HOLD:
            return signal, None

        order = Order(
            timestamp=tick.timestamp,
            symbol=tick.symbol,
            side=signal.side,
            quantity=quantity,
            price=tick.close,
            reason=signal.reason,
        )
        self.broker.execute(order)
        return signal, order

    def on_tick(self, tick: MarketTick) -> Order | None:
        _, order = self.evaluate_tick(tick)
        return order
