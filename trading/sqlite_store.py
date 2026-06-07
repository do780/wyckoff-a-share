"""SQLite persistence for durable trading runtime records."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from trading.models import (
    AccountEquity,
    AlertRecord,
    Fill,
    Order,
    OrderStatus,
    PositionSnapshot,
    PreflightReport,
    RiskEvent,
    Signal,
    utc_now_iso,
)


SCHEMA_VERSION = 1


class SQLiteStore:
    """Small SQLite repository for trading facts and audit records."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        with closing(self.connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA foreign_keys=ON")
                conn.executescript(SCHEMA_SQL)
                conn.execute(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                    ("schema_version", str(SCHEMA_VERSION)),
                )

    def record_signal(self, signal: Signal) -> None:
        data = signal.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO signals
                    (signal_id, strategy, symbol, score, direction, reason, created_at, metadata)
                    VALUES (:signal_id, :strategy, :symbol, :score, :direction, :reason, :created_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"])},
                )

    def record_order(self, order: Order) -> None:
        data = order.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO orders
                    (order_id, intent_id, exchange_order_id, idempotency_key, symbol, side,
                     order_type, quantity, limit_price, filled_quantity, average_price,
                     status, created_at, updated_at, metadata)
                    VALUES
                    (:order_id, :intent_id, :exchange_order_id, :idempotency_key, :symbol, :side,
                     :order_type, :quantity, :limit_price, :filled_quantity, :average_price,
                     :status, :created_at, :updated_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"])},
                )

    def update_order_status(
        self,
        order_id: str,
        status: OrderStatus,
        filled_quantity: float | None = None,
        average_price: float | None = None,
    ) -> None:
        updates = ["status = ?", "updated_at = ?"]
        values: list[Any] = [status.value, utc_now_iso()]
        if filled_quantity is not None:
            updates.append("filled_quantity = ?")
            values.append(filled_quantity)
        if average_price is not None:
            updates.append("average_price = ?")
            values.append(average_price)
        values.append(order_id)

        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    f"UPDATE orders SET {', '.join(updates)} WHERE order_id = ?",
                    values,
                )

    def record_fill(self, fill: Fill) -> None:
        data = fill.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO fills
                    (fill_id, order_id, symbol, side, quantity, price, fee, filled_at, metadata)
                    VALUES
                    (:fill_id, :order_id, :symbol, :side, :quantity, :price, :fee, :filled_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"])},
                )

    def record_position(self, position: PositionSnapshot) -> None:
        data = position.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO positions
                    (symbol, quantity, average_price, mark_price, unrealized_pnl,
                     peak_unrealized_pnl, trough_unrealized_pnl, captured_at, metadata)
                    VALUES
                    (:symbol, :quantity, :average_price, :mark_price, :unrealized_pnl,
                     :peak_unrealized_pnl, :trough_unrealized_pnl, :captured_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"])},
                )
                self._upsert_pnl_peak(conn, position)

    def record_account_equity(self, equity: AccountEquity) -> None:
        data = equity.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO account_equity
                    (equity, available_balance, margin_used, unrealized_pnl,
                     peak_equity, max_drawdown_pct, captured_at, metadata)
                    VALUES
                    (:equity, :available_balance, :margin_used, :unrealized_pnl,
                     :peak_equity, :max_drawdown_pct, :captured_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"])},
                )

    def record_risk_event(self, event: RiskEvent) -> None:
        data = event.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO risk_events
                    (event_id, level, code, message, created_at, metadata)
                    VALUES (:event_id, :level, :code, :message, :created_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"])},
                )

    def record_alert(self, alert: AlertRecord) -> None:
        data = alert.to_dict()
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alerts
                    (alert_id, level, channel, message, delivered, created_at, metadata)
                    VALUES (:alert_id, :level, :channel, :message, :delivered, :created_at, :metadata)
                    """,
                    {**data, "metadata": _json(data["metadata"]), "delivered": int(data["delivered"])},
                )

    def record_preflight(self, report: PreflightReport) -> None:
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO preflight_runs (status, mode, created_at, report_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        report.status.value,
                        report.mode.value,
                        report.created_at,
                        _json(report.to_dict()),
                    ),
                )

    def list_open_orders(self) -> list[sqlite3.Row]:
        open_statuses = (
            OrderStatus.CREATED.value,
            OrderStatus.SUBMITTED.value,
            OrderStatus.ACCEPTED.value,
            OrderStatus.PARTIALLY_FILLED.value,
            OrderStatus.UNKNOWN.value,
        )
        placeholders = ",".join("?" for _ in open_statuses)
        with closing(self.connect()) as conn:
            return list(
                conn.execute(
                    f"SELECT * FROM orders WHERE status IN ({placeholders}) ORDER BY updated_at DESC",
                    open_statuses,
                )
            )

    def latest_equity(self) -> sqlite3.Row | None:
        with closing(self.connect()) as conn:
            return conn.execute(
                "SELECT * FROM account_equity ORDER BY captured_at DESC, id DESC LIMIT 1",
            ).fetchone()

    def latest_positions(self) -> list[sqlite3.Row]:
        with closing(self.connect()) as conn:
            return list(
                conn.execute(
                    """
                    SELECT p.*
                    FROM positions p
                    JOIN (
                        SELECT symbol, MAX(id) AS id
                        FROM positions
                        GROUP BY symbol
                    ) latest ON latest.id = p.id
                    ORDER BY p.symbol
                    """
                )
            )

    def recent_signals(self, limit: int = 50) -> list[sqlite3.Row]:
        with closing(self.connect()) as conn:
            return list(
                conn.execute(
                    "SELECT * FROM signals ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
            )

    def recent_risk_events(self, limit: int = 50) -> list[sqlite3.Row]:
        with closing(self.connect()) as conn:
            return list(
                conn.execute(
                    "SELECT * FROM risk_events ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
            )

    def recent_alerts(self, limit: int = 50) -> list[sqlite3.Row]:
        with closing(self.connect()) as conn:
            return list(
                conn.execute(
                    "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
            )

    def record_bot_command(
        self,
        command_id: str,
        user_id: str,
        command: str,
        accepted: bool,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO bot_commands
                    (command_id, user_id, command, accepted, created_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        command_id,
                        user_id,
                        command,
                        int(accepted),
                        utc_now_iso(),
                        _json(metadata or {}),
                    ),
                )

    def _upsert_pnl_peak(self, conn: sqlite3.Connection, position: PositionSnapshot) -> None:
        current = conn.execute(
            "SELECT * FROM pnl_peaks WHERE symbol = ?",
            (position.symbol,),
        ).fetchone()
        peak = position.unrealized_pnl
        trough = position.unrealized_pnl
        if current:
            peak = max(float(current["peak_unrealized_pnl"]), position.unrealized_pnl)
            trough = min(float(current["trough_unrealized_pnl"]), position.unrealized_pnl)
        conn.execute(
            """
            INSERT OR REPLACE INTO pnl_peaks
            (symbol, peak_unrealized_pnl, trough_unrealized_pnl, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (position.symbol, peak, trough, position.captured_at),
        )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
    signal_id TEXT PRIMARY KEY,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    score REAL NOT NULL,
    direction TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    intent_id TEXT NOT NULL,
    exchange_order_id TEXT,
    idempotency_key TEXT UNIQUE,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    quantity REAL NOT NULL,
    limit_price REAL,
    filled_quantity REAL NOT NULL DEFAULT 0,
    average_price REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    fee REAL NOT NULL DEFAULT 0,
    filled_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(order_id) REFERENCES orders(order_id)
);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    quantity REAL NOT NULL,
    average_price REAL NOT NULL,
    mark_price REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    peak_unrealized_pnl REAL NOT NULL DEFAULT 0,
    trough_unrealized_pnl REAL NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS account_equity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    equity REAL NOT NULL,
    available_balance REAL NOT NULL,
    margin_used REAL NOT NULL DEFAULT 0,
    unrealized_pnl REAL NOT NULL DEFAULT 0,
    peak_equity REAL NOT NULL DEFAULT 0,
    max_drawdown_pct REAL NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS pnl_peaks (
    symbol TEXT PRIMARY KEY,
    peak_unrealized_pnl REAL NOT NULL,
    trough_unrealized_pnl REAL NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_events (
    event_id TEXT PRIMARY KEY,
    level TEXT NOT NULL,
    code TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    level TEXT NOT NULL,
    channel TEXT NOT NULL,
    message TEXT NOT NULL,
    delivered INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS bot_commands (
    command_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    command TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS settlements (
    settlement_id TEXT PRIMARY KEY,
    trading_date TEXT NOT NULL,
    realized_pnl REAL NOT NULL DEFAULT 0,
    unrealized_pnl REAL NOT NULL DEFAULT 0,
    fees REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS preflight_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL,
    mode TEXT NOT NULL,
    created_at TEXT NOT NULL,
    report_json TEXT NOT NULL
);
"""
