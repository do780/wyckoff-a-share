"""Start the trading runtime and execute one scanner cycle.

This runner is intentionally conservative for now. Continuous scheduling will
be added after scanner, broker, Telegram, and Web modules are hardened.
"""

from __future__ import annotations

from brokers.testnet import SimulatedTestnetBroker
from strategies.arbitrage import SignalIntentBuilder
from trading.config import load_trading_config
from trading.execution import ExecutionEngine
from trading.redis_state import RedisRuntimeState
from trading.risk import RiskEngine
from trading.runtime import RuntimeOrchestrator
from trading.scanner import ScannerRuntime
from trading.sqlite_store import SQLiteStore


def main() -> int:
    config = load_trading_config()
    store = SQLiteStore(config.sqlite_path)
    state = RedisRuntimeState(config.redis_url)
    broker = SimulatedTestnetBroker()
    risk = RiskEngine(config, store, state)
    execution = ExecutionEngine(broker, store, risk)
    scanner = ScannerRuntime([], SignalIntentBuilder(), execution, store, state)
    runtime = RuntimeOrchestrator(config, store, state, broker, scanner)

    started = runtime.start()
    print(f"{started.status.value}: {started.reason}")
    if not started.started:
        return 1
    result = runtime.run_cycle()
    print(f"signals={len(result.signals)} orders={len(result.orders)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
