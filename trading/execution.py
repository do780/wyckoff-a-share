"""Order execution hook from strategy intents to broker orders."""

from __future__ import annotations

from brokers.base import BrokerClient
from trading.models import Order, OrderIntent, OrderStatus, utc_now_iso
from trading.risk import RiskEngine
from trading.sqlite_store import SQLiteStore


class ExecutionEngine:
    def __init__(
        self,
        broker: BrokerClient,
        store: SQLiteStore,
        risk: RiskEngine,
    ) -> None:
        self.broker = broker
        self.store = store
        self.risk = risk

    def submit_intent(self, intent: OrderIntent) -> Order:
        decision = self.risk.evaluate(intent)
        if not decision.allowed:
            order = Order(
                order_id=f"rejected-{intent.intent_id}",
                intent_id=intent.intent_id,
                symbol=intent.symbol,
                side=intent.side,
                quantity=intent.quantity,
                status=OrderStatus.REJECTED,
                order_type=intent.order_type,
                limit_price=intent.limit_price,
                idempotency_key=intent.idempotency_key or intent.intent_id,
                created_at=intent.created_at,
                updated_at=utc_now_iso(),
                metadata={"risk_reason": decision.reason},
            )
            self.store.record_order(order)
            return order

        submitted = Order(
            order_id=f"created-{intent.intent_id}",
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            side=intent.side,
            quantity=intent.quantity,
            status=OrderStatus.CREATED,
            order_type=intent.order_type,
            limit_price=intent.limit_price,
            idempotency_key=intent.idempotency_key or intent.intent_id,
            created_at=intent.created_at,
            updated_at=utc_now_iso(),
            metadata={"risk_decision": decision.to_dict()},
        )
        self.store.record_order(submitted)
        broker_order = self.broker.submit_order(intent)
        self.store.record_order(broker_order)
        return broker_order

