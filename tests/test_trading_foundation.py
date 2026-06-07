"""Offline tests for the trading runtime foundation."""

from pathlib import Path
from contextlib import closing
import tempfile
import unittest

from brokers.testnet import SimulatedTestnetBroker
from trading.config import LIVE_TRADING_ACK_TEXT, load_trading_config
from trading.models import (
    AccountEquity,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionSnapshot,
    PreflightStatus,
    RuntimeParams,
    RuntimeStatus,
    TradingMode,
)
from trading.preflight import PreflightRunner
from trading.redis_state import InMemoryRuntimeState
from trading.runtime import RuntimeOrchestrator
from trading.sqlite_store import SQLiteStore


def write_env(path: Path, **values) -> None:
    lines = [f"{key}={value}" for key, value in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TradingConfigTests(unittest.TestCase):
    def test_config_defaults_to_testnet(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            write_env(
                env_path,
                EXCHANGE_API_KEY="key",
                EXCHANGE_API_SECRET="secret",
                REQUIRE_EXCHANGE_CHECKS="false",
            )

            config = load_trading_config(env_path, environ={})

            self.assertEqual(config.mode, TradingMode.TESTNET)
            self.assertFalse(config.live_trading_enabled)

    def test_live_mode_requires_ack(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            write_env(
                env_path,
                TRADING_MODE="live",
                EXCHANGE_API_KEY="key",
                EXCHANGE_API_SECRET="secret",
                LIVE_TRADING_ACK=LIVE_TRADING_ACK_TEXT,
                REQUIRE_EXCHANGE_CHECKS="false",
            )

            config = load_trading_config(env_path, environ={})

            self.assertEqual(config.mode, TradingMode.LIVE)
            self.assertTrue(config.live_trading_enabled)


class SQLiteStoreTests(unittest.TestCase):
    def test_records_orders_equity_positions_and_pnl_peaks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SQLiteStore(Path(tmp_dir) / "runtime.sqlite3")
            store.initialize()
            order = Order(
                order_id="order-1",
                intent_id="intent-1",
                symbol="BTCUSDT",
                side=OrderSide.BUY,
                quantity=1.0,
                order_type=OrderType.LIMIT,
                limit_price=100.0,
                status=OrderStatus.ACCEPTED,
                idempotency_key="idem-1",
            )
            position_a = PositionSnapshot(
                symbol="BTCUSDT",
                quantity=1.0,
                average_price=100.0,
                mark_price=95.0,
                unrealized_pnl=-5.0,
            )
            position_b = PositionSnapshot(
                symbol="BTCUSDT",
                quantity=1.0,
                average_price=100.0,
                mark_price=112.0,
                unrealized_pnl=12.0,
            )

            store.record_order(order)
            store.record_account_equity(AccountEquity(equity=1000.0, available_balance=900.0))
            store.record_position(position_a)
            store.record_position(position_b)

            self.assertEqual(len(store.list_open_orders()), 1)
            self.assertEqual(store.latest_equity()["equity"], 1000.0)
            with closing(store.connect()) as conn:
                peak = conn.execute(
                    "SELECT * FROM pnl_peaks WHERE symbol = ?",
                    ("BTCUSDT",),
                ).fetchone()
            self.assertEqual(peak["peak_unrealized_pnl"], 12.0)
            self.assertEqual(peak["trough_unrealized_pnl"], -5.0)


class RuntimeStateTests(unittest.TestCase):
    def test_in_memory_runtime_state_tracks_controls(self):
        state = InMemoryRuntimeState()
        params = RuntimeParams(max_position_pct=0.1)

        state.set_status(RuntimeStatus.RUNNING)
        state.set_paused(True, "manual")
        state.update_params(params)
        heartbeat = state.heartbeat("runtime")

        self.assertEqual(state.get_status(), RuntimeStatus.RUNNING)
        self.assertTrue(state.is_paused())
        self.assertEqual(state.get_params().max_position_pct, 0.1)
        self.assertIn("T", heartbeat)


class PreflightTests(unittest.TestCase):
    def test_preflight_passes_with_injected_external_checks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            db_path = Path(tmp_dir) / "runtime.sqlite3"
            write_env(
                env_path,
                SQLITE_PATH=str(db_path),
                EXCHANGE_API_KEY="key",
                EXCHANGE_API_SECRET="secret",
                EXCHANGE_REST_URL="https://testnet.example.com",
                DISK_MIN_FREE_MB="1",
            )
            config = load_trading_config(env_path, environ={})

            report = PreflightRunner(
                config,
                redis_check=lambda: (True, "redis ok"),
                rest_check=lambda: (True, "rest ok"),
                position_check=lambda: (True, "positions ok"),
            ).run()

            self.assertEqual(report.status, PreflightStatus.PASS)

    def test_preflight_fails_live_without_ack(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            db_path = Path(tmp_dir) / "runtime.sqlite3"
            write_env(
                env_path,
                TRADING_MODE="live",
                SQLITE_PATH=str(db_path),
                EXCHANGE_API_KEY="key",
                EXCHANGE_API_SECRET="secret",
                DISK_MIN_FREE_MB="1",
            )
            config = load_trading_config(env_path, environ={})

            report = PreflightRunner(
                config,
                redis_check=lambda: (True, "redis ok"),
                rest_check=lambda: (True, "rest ok"),
                position_check=lambda: (True, "positions ok"),
            ).run()

            self.assertEqual(report.status, PreflightStatus.FAIL)


class RuntimeOrchestratorTests(unittest.TestCase):
    def test_runtime_starts_and_recovers_testnet_state(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            db_path = Path(tmp_dir) / "runtime.sqlite3"
            write_env(
                env_path,
                SQLITE_PATH=str(db_path),
                EXCHANGE_API_KEY="key",
                EXCHANGE_API_SECRET="secret",
                DISK_MIN_FREE_MB="1",
            )
            config = load_trading_config(env_path, environ={})
            broker = SimulatedTestnetBroker()
            broker.positions["BTCUSDT"] = PositionSnapshot(
                symbol="BTCUSDT",
                quantity=1.0,
                average_price=100.0,
                mark_price=101.0,
                unrealized_pnl=1.0,
            )
            state = InMemoryRuntimeState()
            store = SQLiteStore(db_path)
            preflight = PreflightRunner(
                config,
                redis_check=lambda: (True, "redis ok"),
                rest_check=lambda: (True, "rest ok"),
                position_check=lambda: (True, "positions ok"),
            )

            result = RuntimeOrchestrator(
                config=config,
                store=store,
                state=state,
                broker=broker,
                preflight=preflight,
            ).start()

            self.assertTrue(result.started)
            self.assertEqual(state.get_status(), RuntimeStatus.RUNNING)
            self.assertFalse(state.is_paused())
            self.assertIsNotNone(store.latest_equity())
            with closing(store.connect()) as conn:
                positions = conn.execute("SELECT * FROM positions").fetchall()
            self.assertEqual(len(positions), 1)

    def test_runtime_default_preflight_uses_supplied_state_and_broker(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            db_path = Path(tmp_dir) / "runtime.sqlite3"
            write_env(
                env_path,
                SQLITE_PATH=str(db_path),
                EXCHANGE_API_KEY="key",
                EXCHANGE_API_SECRET="secret",
                DISK_MIN_FREE_MB="1",
            )
            config = load_trading_config(env_path, environ={})

            result = RuntimeOrchestrator(
                config=config,
                store=SQLiteStore(db_path),
                state=InMemoryRuntimeState(),
                broker=SimulatedTestnetBroker(),
            ).start()

            self.assertTrue(result.started)


if __name__ == "__main__":
    unittest.main()
