"""Trading runtime configuration loaded from .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from trading.models import RuntimeParams, TradingMode


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "runtime.sqlite3"
LIVE_TRADING_ACK_TEXT = "I_UNDERSTAND_THIS_IS_LIVE_TRADING"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(value: str | None, default: float) -> float:
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _parse_int(value: str | None, default: int) -> int:
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def load_env_file(path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Load simple KEY=VALUE entries from a .env file."""
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        values[key.strip()] = value
    return values


@dataclass(frozen=True)
class TradingConfig:
    env_path: Path
    mode: TradingMode
    sqlite_path: Path
    redis_url: str
    exchange_rest_url: str
    exchange_api_key: str
    exchange_api_secret: str
    live_trading_ack: str
    telegram_bot_token: str
    telegram_allowed_user_ids: list[str]
    disk_min_free_mb: int
    require_exchange_checks: bool
    params: RuntimeParams

    @property
    def live_trading_enabled(self) -> bool:
        return (
            self.mode == TradingMode.LIVE
            and self.live_trading_ack == LIVE_TRADING_ACK_TEXT
        )


def load_trading_config(
    env_path: Path = DEFAULT_ENV_PATH,
    environ: dict[str, str] | None = None,
) -> TradingConfig:
    file_values = load_env_file(env_path)
    source = dict(file_values)
    source.update(dict(environ or os.environ))

    mode_value = source.get("TRADING_MODE", TradingMode.TESTNET.value).lower()
    mode = TradingMode.LIVE if mode_value == TradingMode.LIVE.value else TradingMode.TESTNET

    sqlite_path = Path(source.get("SQLITE_PATH", str(DEFAULT_DB_PATH)))
    if not sqlite_path.is_absolute():
        sqlite_path = PROJECT_ROOT / sqlite_path

    params = RuntimeParams(
        max_position_pct=_parse_float(source.get("MAX_POSITION_PCT"), 0.05),
        max_order_value=_parse_float(source.get("MAX_ORDER_VALUE"), 1000.0),
        max_daily_loss_pct=_parse_float(source.get("MAX_DAILY_LOSS_PCT"), 0.02),
        order_rate_limit_per_minute=_parse_int(
            source.get("ORDER_RATE_LIMIT_PER_MINUTE"), 5,
        ),
    )

    return TradingConfig(
        env_path=env_path,
        mode=mode,
        sqlite_path=sqlite_path,
        redis_url=source.get("REDIS_URL", "redis://localhost:6379/0"),
        exchange_rest_url=source.get("EXCHANGE_REST_URL", ""),
        exchange_api_key=source.get("EXCHANGE_API_KEY", ""),
        exchange_api_secret=source.get("EXCHANGE_API_SECRET", ""),
        live_trading_ack=source.get("LIVE_TRADING_ACK", ""),
        telegram_bot_token=source.get("TELEGRAM_BOT_TOKEN", ""),
        telegram_allowed_user_ids=_parse_csv(source.get("TELEGRAM_ALLOWED_USER_IDS")),
        disk_min_free_mb=_parse_int(source.get("DISK_MIN_FREE_MB"), 512),
        require_exchange_checks=_parse_bool(source.get("REQUIRE_EXCHANGE_CHECKS"), True),
        params=params,
    )

