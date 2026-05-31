"""Domain model for the data layer.

Lightweight dataclasses and value objects. No ORM, no heavy abstractions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Symbol:
    """Stock code value object. Normalizes between formats on construction.

    Supported input formats:
      - "000001.SZ", "600519.SH"       (ts_code)
      - "sz000001", "sh600519"         (ashare prefix)
      - "000001.XSHE", "600519.XSHG"  (exchange full name)
      - "000001", "600519"             (bare digits, exchange inferred)
    """

    __slots__ = ("raw", "_ts_code")

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self._ts_code = self._normalize(raw)

    @property
    def ts_code(self) -> str:
        return self._ts_code

    @staticmethod
    def _normalize(code: str) -> str:
        code = code.strip()
        # sh/sz prefix: sz000001 -> 000001.SZ
        if code[:2] in ("sh", "sz"):
            num = code[2:]
            exchange = "SH" if code[:2] == "sh" else "SZ"
            return f"{num}.{exchange}"
        # XSHG/XSHE suffix
        if code.endswith(".XSHG"):
            return code.replace(".XSHG", ".SH")
        if code.endswith(".XSHE"):
            return code.replace(".XSHE", ".SZ")
        # Already ts_code
        if "." in code:
            parts = code.split(".")
            if len(parts) == 2 and parts[1] in ("SH", "SZ"):
                return code
        # Bare digits: infer exchange from first digit
        if code.isdigit():
            exchange = "SH" if code.startswith("6") else "SZ"
            return f"{code}.{exchange}"
        return code

    def to_ashare(self) -> str:
        """Convert to Ashare format: sh600519, sz000001."""
        num, exchange = self._ts_code.split(".")
        prefix = "sh" if exchange == "SH" else "sz"
        return f"{prefix}{num}"

    def __str__(self) -> str:
        return self._ts_code

    def __repr__(self) -> str:
        return f"Symbol({self._ts_code!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Symbol):
            return self._ts_code == other._ts_code
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._ts_code)


@dataclass(frozen=True)
class Bar:
    """Single OHLCV bar. Volume is always in lots (1 lot = 100 shares)."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class DataFrequency(Enum):
    DAILY = "1d"
    WEEKLY = "1w"
    MONTHLY = "1M"
    MINUTE_1 = "1m"
    MINUTE_5 = "5m"
    MINUTE_15 = "15m"
    MINUTE_30 = "30m"
    MINUTE_60 = "60m"


@dataclass(frozen=True)
class ProviderCapabilities:
    """Declares what a provider can deliver."""

    daily_bar: bool = True
    weekly_bar: bool = False
    intraday_bar: bool = False
    fundamentals: bool = False
    industry: bool = False
    moneyflow: bool = False
    financial_indicators: bool = False
    northbound_flow: bool = False
    chip_distribution: bool = False
    margin_trading: bool = False
    max_lookback_days: int = 3650
    rate_limit_per_day: int = 0  # 0 = unlimited
