"""In-memory testnet broker adapter for local runtime development."""

from __future__ import annotations

from trading.models import (
    AccountEquity,
    Order,
    OrderIntent,
    OrderStatus,
    PositionSnapshot,
    utc_now_iso,
)


class SimulatedTestnetBroker:
    name = "simulated_testnet"

    def __init__(self, starting_equity: float = 100000.0) -> None:
        self.starting_equity = starting_equity
        self.orders: dict[str, Order] = {}
        self.positions: dict[str, PositionSnapshot] = {}

    def ping(self) -> bool:
        return True

    def fetch_account_equity(self) -> AccountEquity:
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        return AccountEquity(
            equity=self.starting_equity + unrealized,
            available_balance=self.starting_equity,
            unrealized_pnl=unrealized,
            peak_equity=self.starting_equity + max(unrealized, 0.0),
        )

    def fetch_positions(self) -> list[PositionSnapshot]:
        return list(self.positions.values())

    def fetch_open_orders(self) -> list[Order]:
        return [
            order
            for order in self.orders.values()
            if order.status in {
                OrderStatus.CREATED,
                OrderStatus.SUBMITTED,
                OrderStatus.ACCEPTED,
                OrderStatus.PARTIALLY_FILLED,
                OrderStatus.UNKNOWN,
            }
        ]

    def submit_order(self, intent: OrderIntent) -> Order:
        order_id = f"testnet-{len(self.orders) + 1}"
        order = Order(
            order_id=order_id,
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            side=intent.side,
            quantity=intent.quantity,
            status=OrderStatus.ACCEPTED,
            exchange_order_id=order_id,
            order_type=intent.order_type,
            limit_price=intent.limit_price,
            idempotency_key=intent.idempotency_key,
            created_at=intent.created_at,
            updated_at=utc_now_iso(),
            metadata={"broker": self.name},
        )
        self.orders[order_id] = order
        return order

    def cancel_order(self, order_id: str) -> Order:
        order = self.orders[order_id]
        canceled = Order(
            **{
                **order.to_dict(),
                "side": order.side,
                "order_type": order.order_type,
                "status": OrderStatus.CANCELED,
                "updated_at": utc_now_iso(),
            }
        )
        self.orders[order_id] = canceled
        return canceled

