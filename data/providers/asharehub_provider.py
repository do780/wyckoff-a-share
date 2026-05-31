"""AShareHub provider — wraps the asharehub SDK.

Requires API key (100 req/day). Backup data source.
Also provides: fundamentals, industry, moneyflow, financial indicators.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from data.models import Symbol, ProviderCapabilities

logger = logging.getLogger(__name__)


class AShareHubProvider:
    """Data provider backed by the AShareHub SDK.

    Normalization:
    - Symbol: uses ts_code directly (AShareHub expects this format)
    - Volume: already in lots, no conversion needed
    - trade_date: ensure datetime type
    """

    @property
    def name(self) -> str:
        return "asharehub"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            daily_bar=True,
            weekly_bar=True,
            intraday_bar=False,
            fundamentals=True,
            industry=True,
            moneyflow=True,
            financial_indicators=True,
            max_lookback_days=3650,
            rate_limit_per_day=100,
        )

    def is_available(self) -> bool:
        try:
            from asharehub import AShareHub  # noqa: F401
            return bool(os.environ.get("ASHAREHUB_API_KEY"))
        except ImportError:
            return False

    def _get_client(self):
        from asharehub import AShareHub
        api_key = os.environ["ASHAREHUB_API_KEY"]
        return AShareHub(api_key=api_key, timeout=120.0)

    def _ensure_datetime(
        self, df: pd.DataFrame, col: str = "trade_date"
    ) -> pd.DataFrame:
        if not df.empty and col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            df = df.dropna(subset=[col])
            df = df.sort_values(col).reset_index(drop=True)
        return df

    def fetch_daily(
        self, symbol: Symbol, start_date: str, end_date: str
    ) -> pd.DataFrame:
        client = self._get_client()
        try:
            df = client.market_daily(
                ts_code=str(symbol),
                start_date=start_date,
                end_date=end_date,
                limit=5000,
            )
            return self._ensure_datetime(df)
        finally:
            client.close()

    # --- Extended capabilities (not part of DataProvider Protocol) ---

    def fetch_fundamentals(
        self, symbol: Symbol, start_date: str, end_date: str
    ) -> pd.DataFrame:
        client = self._get_client()
        try:
            df = client.fundamentals(
                ts_code=str(symbol),
                start_date=start_date,
                end_date=end_date,
                limit=5000,
            )
            return self._ensure_datetime(df)
        finally:
            client.close()

    def fetch_industry(self, symbol: Symbol) -> pd.DataFrame:
        client = self._get_client()
        try:
            return client.industry_list(ts_code=str(symbol), limit=1)
        finally:
            client.close()

    def fetch_moneyflow(
        self, symbol: Symbol, start_date: str, end_date: str
    ) -> pd.DataFrame:
        client = self._get_client()
        try:
            df = client.moneyflow(
                ts_code=str(symbol),
                start_date=start_date,
                end_date=end_date,
                limit=5000,
            )
            return self._ensure_datetime(df)
        finally:
            client.close()

    def fetch_financial_indicators(self, symbol: Symbol) -> pd.DataFrame:
        client = self._get_client()
        try:
            return client.financial_indicators(ts_code=str(symbol), limit=20)
        finally:
            client.close()
