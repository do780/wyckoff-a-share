"""Provider protocol, registry, and failover proxy.

Protocol (structural typing) instead of ABC: providers don't need to inherit
from anything, they just need to implement the right methods.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import pandas as pd

from data.models import Symbol, ProviderCapabilities

logger = logging.getLogger(__name__)


# ─── Provider Protocol ───────────────────────────────────────────

@runtime_checkable
class DataProvider(Protocol):
    """Interface that all data providers must satisfy.

    A provider is responsible for:
    - Fetching raw data from its API
    - Mapping provider-specific column names to the canonical schema
    - Normalizing units (e.g., shares -> lots for volume)
    - Converting symbol formats via the Symbol value object

    A provider must NOT do:
    - Wyckoff analysis or event detection
    - Business logic or scoring
    """

    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> ProviderCapabilities: ...

    def is_available(self) -> bool: ...

    def fetch_daily(
        self, symbol: Symbol, start_date: str, end_date: str
    ) -> pd.DataFrame: ...


# ─── Provider Registry ───────────────────────────────────────────

class ProviderRegistry:
    """Dict-based registry with priority ordering.

    Providers are tried in registration order (first registered = primary)
    unless explicit priority is given.
    """

    def __init__(self) -> None:
        self._providers: dict[str, DataProvider] = {}
        self._priority: list[str] = []

    def register(self, provider: DataProvider, priority: int = -1) -> None:
        """Register a provider.

        Args:
            provider: The provider instance.
            priority: Insert position. -1 = append (lowest priority).
                      0 = highest priority.
        """
        name = provider.name
        if name in self._providers:
            logger.warning("Provider '%s' already registered, replacing", name)
            self._priority = [n for n in self._priority if n != name]

        self._providers[name] = provider

        if priority < 0 or priority >= len(self._priority):
            self._priority.append(name)
        else:
            self._priority.insert(priority, name)

    def get(self, name: str) -> DataProvider | None:
        return self._providers.get(name)

    def available_providers(self) -> list[DataProvider]:
        """Return providers in priority order, filtering out unavailable ones."""
        return [
            self._providers[n]
            for n in self._priority
            if n in self._providers and self._providers[n].is_available()
        ]

    def primary(self) -> DataProvider | None:
        available = self.available_providers()
        return available[0] if available else None

    def __contains__(self, name: str) -> bool:
        return name in self._providers


# ─── Failover Proxy ─────────────────────────────────────────────

class FailoverProxy:
    """Wraps a registry and tries providers in priority order.

    Single entry point for data fetching. Handles retry logic so
    individual providers don't need to.
    """

    def __init__(self, registry: ProviderRegistry) -> None:
        self.registry = registry

    def fetch_daily(
        self, symbol: Symbol, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """Try each available provider in priority order.

        Returns the first non-empty result. If all fail, raises the
        last exception encountered.
        """
        last_error: Exception | None = None

        for provider in self.registry.available_providers():
            try:
                logger.debug("Trying provider '%s' for %s", provider.name, symbol)
                df = provider.fetch_daily(symbol, start_date, end_date)
                if df is not None and not df.empty:
                    logger.info(
                        "Provider '%s' returned %d rows for %s",
                        provider.name, len(df), symbol,
                    )
                    return df
                logger.debug("Provider '%s' returned empty data", provider.name)
            except Exception as e:
                logger.warning("Provider '%s' failed: %s", provider.name, e)
                last_error = e

        if last_error:
            raise RuntimeError(
                f"All providers failed for {symbol}. Last error: {last_error}"
            ) from last_error

        raise RuntimeError(
            f"No data source available for {symbol}. "
            "Install Ashare or set ASHAREHUB_API_KEY."
        )
