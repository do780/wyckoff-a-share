"""Runtime scanner that wires signal providers to execution."""

from __future__ import annotations

from dataclasses import dataclass

from strategies.base import IntentBuilder, SignalProvider
from trading.execution import ExecutionEngine
from trading.models import Order, Signal
from trading.redis_state import InMemoryRuntimeState, RedisRuntimeState
from trading.sqlite_store import SQLiteStore


@dataclass(frozen=True)
class ScanCycleResult:
    signals: list[Signal]
    orders: list[Order]


class ScannerRuntime:
    def __init__(
        self,
        providers: list[SignalProvider],
        intent_builder: IntentBuilder,
        execution: ExecutionEngine,
        store: SQLiteStore,
        state: RedisRuntimeState | InMemoryRuntimeState,
    ) -> None:
        self.providers = providers
        self.intent_builder = intent_builder
        self.execution = execution
        self.store = store
        self.state = state

    def run_once(self) -> ScanCycleResult:
        if self.state.is_paused():
            self.state.heartbeat("scanner")
            return ScanCycleResult(signals=[], orders=[])

        signals: list[Signal] = []
        for provider in self.providers:
            provider_signals = provider.scan()
            for signal in provider_signals:
                self.store.record_signal(signal)
            signals.extend(provider_signals)

        intents = self.intent_builder.build_intents(signals)
        orders = [self.execution.submit_intent(intent) for intent in intents]
        self.state.heartbeat("scanner")
        return ScanCycleResult(signals=signals, orders=orders)
