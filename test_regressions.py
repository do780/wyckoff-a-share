"""Focused offline regression tests for core workflow invariants."""

from datetime import datetime, timedelta
import unittest

import pandas as pd

from engine.steps.events import identify_events
from engine.steps.invalidation import assess_invalidation
from engine.steps.trading_range import detect_trading_range
from engine.workflow import _set_trailing_invalidation
from engine.types import InvalidationResult, Phase, PhaseResult, TRResult, TrendDirection


def _dates(count: int) -> list[pd.Timestamp]:
    start = datetime(2025, 1, 1)
    return [pd.Timestamp(start + timedelta(days=i)) for i in range(count)]


class RegressionTests(unittest.TestCase):
    def test_tr_duration_covers_full_merged_windows(self):
        count = 80
        df = pd.DataFrame({
            "trade_date": _dates(count),
            "open": [10.5] * count,
            "high": [11.0] * count,
            "low": [10.0] * count,
            "close": [10.5] * count,
            "vol": [1000.0] * count,
        })

        tr = detect_trading_range(df)

        self.assertTrue(tr.found)
        self.assertGreaterEqual(tr.duration_days, 60)
        self.assertEqual(tr.end, df["trade_date"].iloc[-1].strftime("%Y-%m-%d"))

    def test_markup_and_markdown_invalidation_use_breakout_boundary(self):
        tr = TRResult(found=True, support=10.0, resistance=12.0, height=2.0)

        markup = assess_invalidation(
            PhaseResult(current=Phase.MARKUP.value), tr, [], current_price=13.0,
        )
        markdown = assess_invalidation(
            PhaseResult(current=Phase.MARKDOWN.value), tr, [], current_price=9.0,
        )

        self.assertEqual(markup.price, 12.0)
        self.assertEqual(markdown.price, 10.0)

    def test_phase_confidence_is_clamped(self):
        self.assertEqual(PhaseResult(confidence=1.25).confidence, 1.0)
        self.assertEqual(PhaseResult(confidence=-0.25).confidence, 0.0)

    def test_trailing_invalidation_uses_distinct_status(self):
        count = 25
        df = pd.DataFrame({
            "trade_date": _dates(count),
            "open": [20.0] * count,
            "high": [21.0] * count,
            "low": [19.0] * count,
            "close": [20.0] * count,
            "vol": [1000.0] * count,
        })
        inv = InvalidationResult(status="expired")

        _set_trailing_invalidation(inv, df, current_price=20.0, direction=1)

        self.assertEqual(inv.status, "trailing")
        self.assertEqual(inv.rule, "trailing_stop")

    def test_sc_detection_uses_prior_volume_not_future_volume(self):
        count = 45
        vol = [100.0] * count
        vol[25] = 200.0
        vol[40:] = [1000.0] * 5
        df = pd.DataFrame({
            "trade_date": _dates(count),
            "open": [10.5] * count,
            "high": [11.0] * count,
            "low": [10.0] * count,
            "close": [10.4] * count,
            "vol": vol,
        })
        df.loc[25, "open"] = 10.8
        df.loc[25, "close"] = 10.4
        tr = TRResult(
            found=True,
            start=df["trade_date"].iloc[20].strftime("%Y-%m-%d"),
            end=df["trade_date"].iloc[35].strftime("%Y-%m-%d"),
            support=10.0,
            resistance=11.0,
            height=1.0,
            preceding_trend=TrendDirection.DOWNTREND.value,
        )

        events = identify_events(df, tr)

        self.assertIn("SC", [e.type for e in events])

    def test_st_uses_sc_price_when_ps_precedes_sc(self):
        count = 40
        df = pd.DataFrame({
            "trade_date": _dates(count),
            "open": [10.4] * count,
            "high": [10.8] * count,
            "low": [10.0] * count,
            "close": [10.3] * count,
            "vol": [100.0] * count,
        })
        df.loc[20, ["open", "close", "vol"]] = [10.2, 10.6, 180.0]  # PS
        df.loc[21, ["open", "close", "low", "vol"]] = [10.7, 10.3, 9.5, 180.0]  # SC
        df.loc[22, ["open", "close", "high"]] = [10.3, 10.7, 10.9]  # AR
        df.loc[23, ["low", "vol"]] = [9.6, 70.0]  # ST higher low vs SC
        tr = TRResult(
            found=True,
            start=df["trade_date"].iloc[20].strftime("%Y-%m-%d"),
            end=df["trade_date"].iloc[30].strftime("%Y-%m-%d"),
            support=9.4,
            resistance=11.0,
            height=1.6,
            preceding_trend=TrendDirection.DOWNTREND.value,
        )

        events = identify_events(df, tr)

        self.assertEqual([e.type for e in events[:4]], ["PS", "SC", "AR", "ST"])


if __name__ == "__main__":
    unittest.main()
