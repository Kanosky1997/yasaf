from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .models import Fill, Order, Side

logger = logging.getLogger(__name__)


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, float] = field(default_factory=dict)

    def equity(self, prices: dict[str, float]) -> float:
        position_value = sum(quantity * prices.get(symbol, 0.0) for symbol, quantity in self.positions.items())
        return self.cash + position_value


class PaperBroker:
    def __init__(self, starting_cash: float = 100_000.0, commission_per_order: float = 1.0) -> None:
        self.portfolio = Portfolio(cash=starting_cash)
        self.commission_per_order = commission_per_order
        self.fills: list[Fill] = []

    def execute(self, order: Order) -> Fill | None:
        if order.quantity <= 0 or order.side is Side.HOLD:
            return None

        notional = order.quantity * order.price
        commission = self.commission_per_order

        if order.side is Side.BUY:
            total_cost = notional + commission
            if total_cost > self.portfolio.cash:
                logger.warning(
                    f"BUY order rejected: insufficient cash. "
                    f"Required: {total_cost:.2f}, Available: {self.portfolio.cash:.2f} for {order.symbol}"
                )
                return None
            self.portfolio.cash -= total_cost
            self.portfolio.positions[order.symbol] = self.portfolio.positions.get(order.symbol, 0.0) + order.quantity
        else:
            held = self.portfolio.positions.get(order.symbol, 0.0)
            if order.quantity > held:
                logger.warning(
                    f"SELL order rejected: insufficient position. "
                    f"Required: {order.quantity:.8f}, Held: {held:.8f} for {order.symbol}"
                )
                return None
            self.portfolio.cash += notional - commission
            self.portfolio.positions[order.symbol] = held - order.quantity

        fill = Fill(order=order, commission=commission)
        self.fills.append(fill)
        return fill
