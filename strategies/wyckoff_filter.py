"""Adapter that exposes the existing Wyckoff workflow as runtime signals."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha1

from engine.types import MarketEnvironment, Phase
from engine.workflow import run_workflow
from trading.models import Signal


WorkflowRunner = Callable[..., object]


class WyckoffSignalProvider:
    """Runs the existing Wyckoff analyzer and emits filter signals.

    These signals are intentionally advisory. They should influence strategy
    weight or gating, not directly place orders.
    """

    name = "wyckoff_filter"

    def __init__(
        self,
        symbols: list[str],
        lookback_days: int = 365,
        min_confidence: float = 0.6,
        workflow_runner: WorkflowRunner = run_workflow,
    ) -> None:
        self.symbols = symbols
        self.lookback_days = lookback_days
        self.min_confidence = min_confidence
        self.workflow_runner = workflow_runner

    def scan(self) -> list[Signal]:
        signals: list[Signal] = []
        for symbol in self.symbols:
            output = self.workflow_runner(
                symbol,
                lookback_days=self.lookback_days,
                use_cache=True,
                enable_llm=False,
            )
            phase = getattr(output, "phase", None)
            env = getattr(output, "market_environment", None)
            status = getattr(output, "status", "")
            confidence = float(getattr(phase, "confidence", 0.0) or 0.0)
            direction = _direction_from_phase(getattr(phase, "current", ""))

            if (
                getattr(env, "environment", "") == MarketEnvironment.VOLATILE_NOISY.value
                or status in {"volatile_environment", "no_structure"}
                or confidence < self.min_confidence
            ):
                direction = "neutral"

            signals.append(
                Signal(
                    signal_id=_signal_id(symbol, status, direction, confidence),
                    strategy=self.name,
                    symbol=symbol,
                    score=round(confidence, 4),
                    direction=direction,
                    reason=_reason(status, phase, env),
                    metadata={
                        "status": status,
                        "phase": getattr(phase, "current", ""),
                        "structure_type": getattr(phase, "structure_type", ""),
                        "environment": getattr(env, "environment", ""),
                        "invalidation_price": getattr(getattr(output, "invalidation", None), "price", 0.0),
                    },
                )
            )
        return signals


def _direction_from_phase(phase: str) -> str:
    if phase in {Phase.MARKUP.value, Phase.ACCUMULATION.value}:
        return "bullish"
    if phase in {Phase.MARKDOWN.value, Phase.DISTRIBUTION.value}:
        return "bearish"
    return "neutral"


def _reason(status: str, phase, env) -> str:
    phase_name = getattr(phase, "current", "unknown")
    environment = getattr(env, "environment", "unknown")
    return f"Wyckoff status={status or 'unknown'} phase={phase_name} environment={environment}"


def _signal_id(symbol: str, status: str, direction: str, confidence: float) -> str:
    raw = f"{symbol}:{status}:{direction}:{confidence:.4f}"
    return f"wyckoff-{sha1(raw.encode('utf-8')).hexdigest()[:16]}"

