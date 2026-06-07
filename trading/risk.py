"""Risk gate for order intents."""

from __future__ import annotations

from hashlib import sha1

from trading.config import TradingConfig
from trading.models import AlertLevel, OrderIntent, RiskDecision, RiskEvent, TradingMode, utc_now_iso
from trading.redis_state import InMemoryRuntimeState, RedisRuntimeState
from trading.sqlite_store import SQLiteStore


class RiskEngine:
    def __init__(
        self,
        config: TradingConfig,
        store: SQLiteStore,
        state: RedisRuntimeState | InMemoryRuntimeState,
    ) -> None:
        self.config = config
        self.store = store
        self.state = state

    def evaluate(self, intent: OrderIntent) -> RiskDecision:
        if self.state.is_paused():
            return self._reject(intent, "runtime is paused")
        if self.config.mode == TradingMode.LIVE and not self.config.live_trading_enabled:
            return self._reject(intent, "live trading is not explicitly acknowledged")
        if intent.quantity <= 0:
            return self._reject(intent, "quantity must be positive")
        if intent.order_type.value == "limit" and (intent.limit_price is None or intent.limit_price <= 0):
            return self._reject(intent, "limit price must be positive")

        order_value = self._order_value(intent)
        params = self.state.get_params() or self.config.params
        if order_value > params.max_order_value:
            return self._reject(
                intent,
                f"order value {order_value:.2f} exceeds max {params.max_order_value:.2f}",
                order_value,
            )

        latest_equity = self.store.latest_equity()
        if latest_equity is not None:
            equity = float(latest_equity["equity"])
            if equity > 0 and order_value / equity > params.max_position_pct:
                return self._reject(
                    intent,
                    f"order value exceeds max position pct {params.max_position_pct:.2%}",
                    order_value,
                )

        return RiskDecision(True, "allowed", order_value)

    def _order_value(self, intent: OrderIntent) -> float:
        return float(intent.quantity) * float(intent.limit_price or 0.0)

    def _reject(
        self,
        intent: OrderIntent,
        reason: str,
        order_value: float = 0.0,
    ) -> RiskDecision:
        event = RiskEvent(
            event_id=_risk_event_id(intent.intent_id, reason),
            level=AlertLevel.WARNING,
            code="order_rejected",
            message=reason,
            created_at=utc_now_iso(),
            metadata={"intent": intent.to_dict(), "order_value": order_value},
        )
        self.store.record_risk_event(event)
        return RiskDecision(False, reason, order_value)


def _risk_event_id(intent_id: str, reason: str) -> str:
    raw = f"{intent_id}:{reason}"
    return f"risk-{sha1(raw.encode('utf-8')).hexdigest()[:16]}"

