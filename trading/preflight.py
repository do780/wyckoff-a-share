"""Startup checks for the trading runtime."""

from __future__ import annotations

import shutil
import urllib.request
from collections.abc import Callable

from trading.config import LIVE_TRADING_ACK_TEXT, TradingConfig
from trading.models import PreflightCheck, PreflightReport, PreflightStatus, TradingMode
from trading.sqlite_store import SQLiteStore


CheckFn = Callable[[], tuple[bool, str]]


class PreflightRunner:
    def __init__(
        self,
        config: TradingConfig,
        redis_check: CheckFn | None = None,
        rest_check: CheckFn | None = None,
        position_check: CheckFn | None = None,
    ) -> None:
        self.config = config
        self.redis_check = redis_check
        self.rest_check = rest_check
        self.position_check = position_check

    def run(self) -> PreflightReport:
        checks = [
            self._check_env_file(),
            self._check_mode_safety(),
            self._check_api_keys(),
            self._check_sqlite(),
            self._check_disk_space(),
            self._check_redis(),
            self._check_exchange_rest(),
            self._check_positions(),
            self._check_risk_params(),
        ]
        status = PreflightStatus.PASS
        if any(c.status == PreflightStatus.FAIL for c in checks):
            status = PreflightStatus.FAIL
        elif any(c.status == PreflightStatus.WARN for c in checks):
            status = PreflightStatus.WARN
        return PreflightReport(status=status, checks=checks, mode=self.config.mode)

    def _check_env_file(self) -> PreflightCheck:
        if self.config.env_path.exists():
            return _pass("env_file", f"found {self.config.env_path}")
        return _fail("env_file", f"missing {self.config.env_path}")

    def _check_mode_safety(self) -> PreflightCheck:
        if self.config.mode == TradingMode.TESTNET:
            return _pass("mode_safety", "defaulting to testnet mode")
        if self.config.live_trading_ack == LIVE_TRADING_ACK_TEXT:
            return _pass("mode_safety", "live trading acknowledgement present")
        return _fail("mode_safety", "live mode requires explicit LIVE_TRADING_ACK")

    def _check_api_keys(self) -> PreflightCheck:
        missing = []
        if not self.config.exchange_api_key:
            missing.append("EXCHANGE_API_KEY")
        if not self.config.exchange_api_secret:
            missing.append("EXCHANGE_API_SECRET")
        if missing:
            return _fail("api_keys", f"missing {', '.join(missing)}")
        return _pass("api_keys", "exchange API credentials present")

    def _check_sqlite(self) -> PreflightCheck:
        try:
            SQLiteStore(self.config.sqlite_path).initialize()
            return _pass("sqlite", f"ready {self.config.sqlite_path}")
        except Exception as exc:
            return _fail("sqlite", f"sqlite initialization failed: {exc}")

    def _check_disk_space(self) -> PreflightCheck:
        usage = shutil.disk_usage(self.config.sqlite_path.parent)
        free_mb = usage.free // (1024 * 1024)
        if free_mb < self.config.disk_min_free_mb:
            return _fail(
                "disk_space",
                f"free disk {free_mb}MB below minimum {self.config.disk_min_free_mb}MB",
            )
        return _pass("disk_space", f"free disk {free_mb}MB")

    def _check_redis(self) -> PreflightCheck:
        if self.redis_check:
            return _check_external("redis", self.redis_check)
        try:
            from trading.redis_state import RedisRuntimeState

            state = RedisRuntimeState(self.config.redis_url)
            if state.ping():
                return _pass("redis", "redis ping ok")
        except Exception as exc:
            return _fail("redis", f"redis check failed: {exc}")
        return _fail("redis", "redis ping failed")

    def _check_exchange_rest(self) -> PreflightCheck:
        if self.rest_check:
            return _check_external("exchange_rest", self.rest_check)
        if not self.config.require_exchange_checks:
            return _warn("exchange_rest", "exchange REST check disabled")
        if not self.config.exchange_rest_url:
            return _fail("exchange_rest", "missing EXCHANGE_REST_URL")
        try:
            request = urllib.request.Request(
                self.config.exchange_rest_url,
                method="GET",
                headers={"User-Agent": "wyckoff-a-share-preflight"},
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                if 200 <= response.status < 500:
                    return _pass("exchange_rest", f"REST reachable ({response.status})")
                return _fail("exchange_rest", f"unexpected REST status {response.status}")
        except Exception as exc:
            return _fail("exchange_rest", f"REST check failed: {exc}")

    def _check_positions(self) -> PreflightCheck:
        if self.position_check:
            return _check_external("positions", self.position_check)
        if not self.config.require_exchange_checks:
            return _warn("positions", "position check disabled")
        return _fail("positions", "position check requires broker adapter")

    def _check_risk_params(self) -> PreflightCheck:
        params = self.config.params
        if not (0 < params.max_position_pct <= 1):
            return _fail("risk_params", "MAX_POSITION_PCT must be within (0, 1]")
        if params.max_order_value <= 0:
            return _fail("risk_params", "MAX_ORDER_VALUE must be positive")
        if not (0 < params.max_daily_loss_pct <= 1):
            return _fail("risk_params", "MAX_DAILY_LOSS_PCT must be within (0, 1]")
        if params.order_rate_limit_per_minute <= 0:
            return _fail("risk_params", "ORDER_RATE_LIMIT_PER_MINUTE must be positive")
        return _pass("risk_params", "risk parameters valid")


def _check_external(name: str, fn: CheckFn) -> PreflightCheck:
    try:
        ok, message = fn()
    except Exception as exc:
        return _fail(name, f"{name} check failed: {exc}")
    return _pass(name, message) if ok else _fail(name, message)


def _pass(name: str, message: str) -> PreflightCheck:
    return PreflightCheck(name=name, status=PreflightStatus.PASS, message=message)


def _warn(name: str, message: str) -> PreflightCheck:
    return PreflightCheck(name=name, status=PreflightStatus.WARN, message=message)


def _fail(name: str, message: str) -> PreflightCheck:
    return PreflightCheck(name=name, status=PreflightStatus.FAIL, message=message)

