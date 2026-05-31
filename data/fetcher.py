"""Data fetching layer.

主力: Ashare (新浪/腾讯, 无限制, 无需 API Key)
备选: AShareHub SDK (需 API Key, 100次/天)

MarketData is a convenience facade that delegates to providers via the registry.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

from data.models import Symbol
from data.provider import ProviderRegistry, FailoverProxy
from data.providers.ashare_provider import AshareProvider
from data.providers.asharehub_provider import AShareHubProvider

logger = logging.getLogger(__name__)


# ─── Default Registry ────────────────────────────────────────────

_default_registry: ProviderRegistry | None = None


def get_default_registry() -> ProviderRegistry:
    """Build and cache the default provider registry."""
    global _default_registry
    if _default_registry is None:
        _default_registry = ProviderRegistry()
        _default_registry.register(AshareProvider(), priority=0)
        _default_registry.register(AShareHubProvider(), priority=1)
    return _default_registry


# ─── Legacy API (backward compatible) ────────────────────────────

def fetch_market_daily(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """日 K 线 (OHLCV), 自动选择数据源."""
    registry = get_default_registry()
    proxy = FailoverProxy(registry)
    return proxy.fetch_daily(Symbol(ts_code), start_date, end_date)


def fetch_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    """日线聚合为周线 (fallback)."""
    if df_daily.empty:
        return pd.DataFrame()
    df = df_daily.set_index("trade_date").copy()
    weekly = df.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "vol": "sum",
    }).dropna()
    return weekly.reset_index()


def fetch_weekly_native(symbol: Symbol, count: int = 100) -> pd.DataFrame:
    """从 Ashare 直接获取周线数据 (frequency='1w')."""
    try:
        provider = AshareProvider()
        if provider.is_available():
            return provider.fetch_weekly(symbol, count=count)
    except Exception:
        pass
    return pd.DataFrame()


def _safe_asharehub_call(func, *args, **kwargs) -> pd.DataFrame:
    """Wrapper for AShareHub calls — return empty DataFrame on any error."""
    try:
        return func(*args, **kwargs)
    except Exception:
        return pd.DataFrame()


def fetch_fundamentals(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """换手率、PE、PB 等估值指标 (仅 AShareHub, 失败静默返回空)."""
    registry = get_default_registry()
    provider = registry.get("asharehub")
    if provider is None or not provider.is_available():
        return pd.DataFrame()
    if not provider.capabilities.fundamentals:
        return pd.DataFrame()
    if not hasattr(provider, "fetch_fundamentals"):
        return pd.DataFrame()
    return _safe_asharehub_call(
        provider.fetch_fundamentals, Symbol(ts_code), start_date, end_date
    )


def fetch_industry(ts_code: str) -> pd.DataFrame:
    """所属行业 (仅 AShareHub, 失败静默返回空)."""
    registry = get_default_registry()
    provider = registry.get("asharehub")
    if provider is None or not provider.is_available():
        return pd.DataFrame()
    if not provider.capabilities.industry:
        return pd.DataFrame()
    if not hasattr(provider, "fetch_industry"):
        return pd.DataFrame()
    return _safe_asharehub_call(provider.fetch_industry, Symbol(ts_code))


def fetch_moneyflow(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """个股资金流 (仅 AShareHub, 失败静默返回空)."""
    registry = get_default_registry()
    provider = registry.get("asharehub")
    if provider is None or not provider.is_available():
        return pd.DataFrame()
    if not provider.capabilities.moneyflow:
        return pd.DataFrame()
    if not hasattr(provider, "fetch_moneyflow"):
        return pd.DataFrame()
    return _safe_asharehub_call(
        provider.fetch_moneyflow, Symbol(ts_code), start_date, end_date
    )


def fetch_financial_indicators(ts_code: str) -> pd.DataFrame:
    """财报指标 (仅 AShareHub, 失败静默返回空)."""
    registry = get_default_registry()
    provider = registry.get("asharehub")
    if provider is None or not provider.is_available():
        return pd.DataFrame()
    if not provider.capabilities.financial_indicators:
        return pd.DataFrame()
    if not hasattr(provider, "fetch_financial_indicators"):
        return pd.DataFrame()
    return _safe_asharehub_call(provider.fetch_financial_indicators, Symbol(ts_code))


# ─── MarketData Facade ───────────────────────────────────────────

class MarketData:
    """Convenience facade. Delegates to providers via the registry."""

    def __init__(
        self,
        ts_code: str,
        lookback_days: int = 365,
        registry: ProviderRegistry | None = None,
    ) -> None:
        self.ts_code = ts_code
        symbol = Symbol(ts_code)
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

        reg = registry or get_default_registry()
        proxy = FailoverProxy(reg)

        self.daily = proxy.fetch_daily(symbol, start_date, end_date)

        # Defensive: remove NaT dates and filter to valid range
        if not self.daily.empty and "trade_date" in self.daily.columns:
            self.daily = self.daily.dropna(subset=["trade_date"])
            cutoff = pd.Timestamp("1990-01-01")
            self.daily = self.daily[self.daily["trade_date"] >= cutoff]
            self.daily = self.daily.sort_values("trade_date").reset_index(drop=True)

        # Weekly: try native Ashare weekly first, fall back to daily resample
        self.weekly = fetch_weekly_native(symbol, count=100)
        if self.weekly.empty:
            self.weekly = fetch_weekly(self.daily).tail(100).reset_index(drop=True)

    def _load_extended(self, ts_code: str, start_date: str, end_date: str) -> None:
        """Lazy-load AShareHub-specific data on first access."""
        if not hasattr(self, "_extended_loaded"):
            self.fundamentals = fetch_fundamentals(ts_code, start_date, end_date)
            self.industry = fetch_industry(ts_code)
            self.moneyflow = fetch_moneyflow(ts_code, start_date, end_date)
            self.financials = fetch_financial_indicators(ts_code)
            self._extended_loaded = True

    @property
    def has_data(self) -> bool:
        return not self.daily.empty

    @property
    def trading_days(self) -> int:
        return len(self.daily)
