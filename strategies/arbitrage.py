"""Minimal arbitrage strategy hook for converting opportunities into intents."""

from __future__ import annotations

from hashlib import sha1

from trading.models import OrderIntent, OrderSide, OrderType, Signal


class SignalIntentBuilder:
    """Convert actionable strategy signals into order intents.

    This is deliberately conservative: neutral signals are ignored, and price
    plus quantity must be present in signal metadata.
    """

    name = "signal_intent_builder"

    def build_intents(self, signals: list[Signal]) -> list[OrderIntent]:
        intents: list[OrderIntent] = []
        for signal in signals:
            if signal.direction not in {"buy", "sell", "bullish", "bearish"}:
                continue
            quantity = float(signal.metadata.get("quantity", 0.0) or 0.0)
            price = float(signal.metadata.get("price", 0.0) or 0.0)
            if quantity <= 0 or price <= 0:
                continue
            side = OrderSide.BUY if signal.direction in {"buy", "bullish"} else OrderSide.SELL
            intent_id = _intent_id(signal.signal_id, signal.symbol, side.value, quantity, price)
            intents.append(
                OrderIntent(
                    intent_id=intent_id,
                    symbol=signal.symbol,
                    side=side,
                    quantity=quantity,
                    order_type=OrderType.LIMIT,
                    limit_price=price,
                    strategy=signal.strategy,
                    idempotency_key=intent_id,
                    metadata={"source_signal_id": signal.signal_id, **signal.metadata},
                )
            )
        return intents


def _intent_id(signal_id: str, symbol: str, side: str, quantity: float, price: float) -> str:
    raw = f"{signal_id}:{symbol}:{side}:{quantity:.8f}:{price:.8f}"
    return f"intent-{sha1(raw.encode('utf-8')).hexdigest()[:16]}"

