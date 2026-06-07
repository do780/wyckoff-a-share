"""Offline tests for module hooks on top of the trading foundation."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from alerts.telegram import TelegramControlBot
from brokers.testnet import SimulatedTestnetBroker
from engine.types import MarketEnvironment, Phase
from strategies.arbitrage import SignalIntentBuilder
from strategies.wyckoff_filter import WyckoffSignalProvider
from trading.config import load_trading_config
from trading.execution import ExecutionEngine
from trading.models import AccountEquity, RuntimeStatus, Signal
from trading.redis_state import InMemoryRuntimeState
from trading.risk import RiskEngine
from trading.runtime import RuntimeOrchestrator
from trading.scanner import ScannerRuntime
from trading.sqlite_store import SQLiteStore


def write_env(path: Path, **values) -> None:
    lines = [f"{key}={value}" for key, value in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class StaticProvider:
    name = "static_provider"

    def __init__(self, signals: list[Signal]) -> None:
        self.signals = signals

    def scan(self) -> list[Signal]:
        return self.signals


def build_context(tmp_dir: str):
    env_path = Path(tmp_dir) / ".env"
    db_path = Path(tmp_dir) / "runtime.sqlite3"
    write_env(
        env_path,
        SQLITE_PATH=str(db_path),
        EXCHANGE_API_KEY="key",
        EXCHANGE_API_SECRET="secret",
        DISK_MIN_FREE_MB="1",
        MAX_ORDER_VALUE="1000",
        MAX_POSITION_PCT="0.5",
    )
    config = load_trading_config(env_path, environ={})
    store = SQLiteStore(db_path)
    store.initialize()
    state = InMemoryRuntimeState()
    state.set_status(RuntimeStatus.RUNNING)
    state.update_params(config.params)
    store.record_account_equity(AccountEquity(equity=10000.0, available_balance=10000.0))
    return config, store, state


class ScannerHookTests(unittest.TestCase):
    def test_scanner_executes_allowed_signal_order(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config, store, state = build_context(tmp_dir)
            signal = Signal(
                signal_id="sig-1",
                strategy="arbitrage",
                symbol="BTCUSDT",
                score=0.9,
                direction="buy",
                reason="spread",
                metadata={"quantity": 1.0, "price": 100.0},
            )
            broker = SimulatedTestnetBroker()
            risk = RiskEngine(config, store, state)
            execution = ExecutionEngine(broker, store, risk)
            scanner = ScannerRuntime(
                [StaticProvider([signal])],
                SignalIntentBuilder(),
                execution,
                store,
                state,
            )

            result = scanner.run_once()

            self.assertEqual(len(result.signals), 1)
            self.assertEqual(len(result.orders), 1)
            self.assertEqual(result.orders[0].status.value, "accepted")
            self.assertEqual(len(store.list_open_orders()), 1)

    def test_scanner_records_risk_rejection(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config, store, state = build_context(tmp_dir)
            signal = Signal(
                signal_id="sig-2",
                strategy="arbitrage",
                symbol="BTCUSDT",
                score=0.9,
                direction="buy",
                reason="spread",
                metadata={"quantity": 2.0, "price": 1000.0},
            )
            broker = SimulatedTestnetBroker()
            scanner = ScannerRuntime(
                [StaticProvider([signal])],
                SignalIntentBuilder(),
                ExecutionEngine(broker, store, RiskEngine(config, store, state)),
                store,
                state,
            )

            result = scanner.run_once()

            self.assertEqual(result.orders[0].status.value, "rejected")
            self.assertEqual(len(store.recent_risk_events()), 1)

    def test_runtime_run_cycle_delegates_to_scanner(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config, store, state = build_context(tmp_dir)
            signal = Signal(
                signal_id="sig-3",
                strategy="arbitrage",
                symbol="ETHUSDT",
                score=0.8,
                direction="neutral",
                reason="observe only",
            )
            broker = SimulatedTestnetBroker()
            scanner = ScannerRuntime(
                [StaticProvider([signal])],
                SignalIntentBuilder(),
                ExecutionEngine(broker, store, RiskEngine(config, store, state)),
                store,
                state,
            )
            runtime = RuntimeOrchestrator(config, store, state, broker, scanner)

            result = runtime.run_cycle()

            self.assertEqual(len(result.signals), 1)
            self.assertEqual(len(result.orders), 0)


class WyckoffHookTests(unittest.TestCase):
    def test_wyckoff_provider_emits_advisory_signal(self):
        def fake_workflow(symbol, **kwargs):
            return SimpleNamespace(
                status="complete",
                phase=SimpleNamespace(
                    current=Phase.MARKUP.value,
                    confidence=0.75,
                    structure_type="markup",
                ),
                market_environment=SimpleNamespace(
                    environment=MarketEnvironment.TRADING_RANGE.value,
                ),
                invalidation=SimpleNamespace(price=100.0),
            )

        provider = WyckoffSignalProvider(["600519.SH"], workflow_runner=fake_workflow)

        signals = provider.scan()

        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].strategy, "wyckoff_filter")
        self.assertEqual(signals[0].direction, "bullish")
        self.assertEqual(signals[0].metadata["invalidation_price"], 100.0)


class TelegramHookTests(unittest.TestCase):
    def test_telegram_commands_control_runtime_state(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            _, store, state = build_context(tmp_dir)
            bot = TelegramControlBot(
                token="",
                allowed_user_ids=["42"],
                store=store,
                state=state,
            )

            self.assertIn("status=", bot.handle_command("42", "/status"))
            self.assertEqual(bot.handle_command("42", "/pause maintenance"), "paused: maintenance")
            self.assertTrue(state.is_paused())
            self.assertEqual(bot.handle_command("42", "/resume"), "resumed")
            self.assertFalse(state.is_paused())
            self.assertEqual(bot.handle_command("42", "/set max_order_value 500"), "updated max_order_value=500.0")
            self.assertEqual(state.get_params().max_order_value, 500.0)
            self.assertEqual(bot.handle_command("7", "/status"), "unauthorized")


class FlaskHookTests(unittest.TestCase):
    def test_flask_status_api_returns_runtime_snapshot(self):
        try:
            import flask  # noqa: F401
        except ImportError:
            self.skipTest("flask is not installed in this environment")

        from web.flask_app import create_app

        with tempfile.TemporaryDirectory() as tmp_dir:
            _, store, state = build_context(tmp_dir)
            state.set_status(RuntimeStatus.RUNNING)
            app = create_app(store, state)

            response = app.test_client().get("/api/status")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()["status"], "running")


if __name__ == "__main__":
    unittest.main()
