"""Core trading runtime data models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TradingMode(StrEnum):
    TESTNET = "testnet"
    LIVE = "live"


class RuntimeStatus(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    DEGRADED = "degraded"
    STOPPED = "stopped"


class PreflightStatus(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(StrEnum):
    CREATED = "created"
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELED = "canceled"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


class AlertLevel(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class RuntimeParams:
    max_position_pct: float = 0.05
    max_order_value: float = 1000.0
    max_daily_loss_pct: float = 0.02
    order_rate_limit_per_minute: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    order_value: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Signal:
    signal_id: str
    strategy: str
    symbol: str
    score: float
    direction: str
    reason: str
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrderIntent:
    intent_id: str
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.LIMIT
    limit_price: float | None = None
    strategy: str = ""
    idempotency_key: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["side"] = self.side.value
        data["order_type"] = self.order_type.value
        return data


@dataclass(frozen=True)
class Order:
    order_id: str
    intent_id: str
    symbol: str
    side: OrderSide
    quantity: float
    status: OrderStatus
    exchange_order_id: str = ""
    order_type: OrderType = OrderType.LIMIT
    limit_price: float | None = None
    filled_quantity: float = 0.0
    average_price: float = 0.0
    idempotency_key: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["side"] = self.side.value
        data["status"] = self.status.value
        data["order_type"] = self.order_type.value
        return data


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    fee: float = 0.0
    filled_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["side"] = self.side.value
        return data


@dataclass(frozen=True)
class PositionSnapshot:
    symbol: str
    quantity: float
    average_price: float
    mark_price: float
    unrealized_pnl: float
    peak_unrealized_pnl: float = 0.0
    trough_unrealized_pnl: float = 0.0
    captured_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AccountEquity:
    equity: float
    available_balance: float
    margin_used: float = 0.0
    unrealized_pnl: float = 0.0
    peak_equity: float = 0.0
    max_drawdown_pct: float = 0.0
    captured_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskEvent:
    event_id: str
    level: AlertLevel
    code: str
    message: str
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["level"] = self.level.value
        return data


@dataclass(frozen=True)
class AlertRecord:
    alert_id: str
    level: AlertLevel
    channel: str
    message: str
    delivered: bool = False
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["level"] = self.level.value
        return data


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    status: PreflightStatus
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass(frozen=True)
class PreflightReport:
    status: PreflightStatus
    checks: list[PreflightCheck]
    mode: TradingMode
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def ok(self) -> bool:
        return self.status != PreflightStatus.FAIL

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "mode": self.mode.value,
            "created_at": self.created_at,
            "checks": [c.to_dict() for c in self.checks],
        }
