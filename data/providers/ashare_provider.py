"""Ashare provider — wraps the Sina/Tencent APIs.

Free, unlimited, no API key. Primary data source.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from data.models import Symbol, ProviderCapabilities

logger = logging.getLogger(__name__)


class AshareProvider:
    """Data provider backed by the Ashare library (Sina + Tencent APIs).

    Normalization:
    - Symbol: Symbol.to_ashare()
    - Volume: shares / 100 -> lots
    - Columns: volume -> vol, index -> trade_date
    """

    @property
    def name(self) -> str:
        return "ashare"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            daily_bar=True,
            weekly_bar=True,
            intraday_bar=True,
            fundamentals=False,
            industry=False,
            moneyflow=False,
            financial_indicators=False,
            max_lookback_days=3650,
            rate_limit_per_day=0,
        )

    def is_available(self) -> bool:
        try:
            from Ashare import get_price  # noqa: F401
            return True
        except ImportError:
            return False

    def fetch_daily(
        self, symbol: Symbol, start_date: str, end_date: str
    ) -> pd.DataFrame:
        from Ashare import get_price as _ashare_get_price

        code = symbol.to_ashare()
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        lookback = (end_dt - start_dt).days + 30
        count = max(lookback, 120)

        df = _ashare_get_price(code, end_date=end_date, count=count, frequency="1d")

        if df is None or df.empty:
            return pd.DataFrame()

        # --- Normalization ---
        df = df.reset_index()

        # Index column name varies; standardize to trade_date
        idx_col = df.columns[0]
        df = df.rename(columns={idx_col: "trade_date", "volume": "vol"})

        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df.dropna(subset=["trade_date"])

        # Ashare volume is in shares; convert to lots
        if "vol" in df.columns:
            df["vol"] = pd.to_numeric(df["vol"], errors="coerce") / 100.0

        for col in ("open", "high", "low", "close", "vol"):
            if col in df.columns:
                df[col] = df[col].astype(float)

        # Filter to requested date range
        df = df[
            (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
        ]
        df = df.sort_values("trade_date").reset_index(drop=True)

        return df

    def fetch_weekly(
        self, symbol: Symbol, count: int = 100,
    ) -> pd.DataFrame:
        """Fetch weekly K-line directly from Ashare (frequency='1w')."""
        from Ashare import get_price as _ashare_get_price

        code = symbol.to_ashare()
        count = max(count, 30)

        df = _ashare_get_price(code, count=count, frequency="1w")

        if df is None or df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        idx_col = df.columns[0]
        df = df.rename(columns={idx_col: "trade_date", "volume": "vol"})

        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
        df = df.dropna(subset=["trade_date"])

        if "vol" in df.columns:
            df["vol"] = pd.to_numeric(df["vol"], errors="coerce") / 100.0

        for col in ("open", "high", "low", "close", "vol"):
            if col in df.columns:
                df[col] = df[col].astype(float)

        df = df.sort_values("trade_date").reset_index(drop=True)
        return df
