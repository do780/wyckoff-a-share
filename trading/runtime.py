"""Trading runtime orchestration."""

from __future__ import annotations

from dataclasses import dataclass

from brokers.base import BrokerClient
from trading.config import TradingConfig
from trading.models import RuntimeStatus
from trading.preflight import PreflightRunner
from trading.redis_state import InMemoryRuntimeState, RedisRuntimeState
from trading.scanner import ScanCycleResult, ScannerRuntime
from trading.sqlite_store import SQLiteStore


@dataclass(frozen=True)
class RuntimeStartResult:
    started: bool
    status: RuntimeStatus
    reason: str


class RuntimeOrchestrator:
    """Coordinates preflight, recovery, durable store, and runtime state."""

    def __init__(
        self,
        config: TradingConfig,
        store: SQLiteStore | None = None,
        state: RedisRuntimeState | InMemoryRuntimeState | None = None,
        broker: BrokerClient | None = None,
        scanner: ScannerRuntime | None = None,
        preflight: PreflightRunner | None = None,
    ) -> None:
        self.config = config
        self.store = store or SQLiteStore(config.sqlite_path)
        self.state = state or RedisRuntimeState(config.redis_url)
        self.broker = broker
        self.scanner = scanner
        self.preflight = preflight or PreflightRunner(
            config,
            redis_check=self._check_state,
            rest_check=self._check_broker_ping if broker else None,
            position_check=self._check_broker_positions if broker else None,
        )

    def start(self) -> RuntimeStartResult:
        self.state.set_status(RuntimeStatus.STARTING)
        self.store.initialize()

        report = self.preflight.run()
        self.store.record_preflight(report)
        self.state.set_preflight_summary(report.to_dict())
        if not report.ok:
            self.state.set_paused(True, "preflight failed")
            self.state.set_status(RuntimeStatus.PAUSED)
            return RuntimeStartResult(False, RuntimeStatus.PAUSED, "preflight failed")

        if self.broker is not None:
            self.recover_from_broker()

        self.state.update_params(self.config.params)
        self.state.set_paused(False)
        self.state.set_status(RuntimeStatus.RUNNING)
        self.state.heartbeat("runtime")
        return RuntimeStartResult(True, RuntimeStatus.RUNNING, "runtime started")

    def run_cycle(self) -> ScanCycleResult:
        if self.scanner is None:
            return ScanCycleResult(signals=[], orders=[])
        result = self.scanner.run_once()
        self.state.heartbeat("runtime")
        return result

    def recover_from_broker(self) -> None:
        if self.broker is None:
            return
        for position in self.broker.fetch_positions():
            self.store.record_position(position)
        self.store.record_account_equity(self.broker.fetch_account_equity())
        for order in self.broker.fetch_open_orders():
            self.store.record_order(order)

    def _check_state(self) -> tuple[bool, str]:
        return (self.state.ping(), "runtime state ok")

    def _check_broker_ping(self) -> tuple[bool, str]:
        if self.broker is None:
            return (False, "broker not configured")
        return (self.broker.ping(), f"{self.broker.name} reachable")

    def _check_broker_positions(self) -> tuple[bool, str]:
        if self.broker is None:
            return (False, "broker not configured")
        positions = self.broker.fetch_positions()
        return (True, f"positions readable ({len(positions)})")
