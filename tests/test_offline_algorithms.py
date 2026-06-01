"""Offline algorithm tests backed by deterministic CSV fixtures."""

from pathlib import Path
import unittest

import pandas as pd

from engine.steps.environment import classify_environment
from engine.steps.events import identify_events
from engine.steps.invalidation import assess_invalidation, check_invalidation_triggered
from engine.steps.trading_range import detect_trading_range
from engine.steps.trend import identify_trend
from engine.steps.volume import compute_volume_features
from engine.types import Phase, PhaseResult, TRResult, TrendDirection


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> pd.DataFrame:
    df = pd.read_csv(FIXTURE_DIR / name, parse_dates=["trade_date"])
    return df.sort_values("trade_date").reset_index(drop=True)


def tr_from_fixture(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    support: float,
    resistance: float,
    preceding_trend: str,
) -> TRResult:
    return TRResult(
        start=df["trade_date"].iloc[start_idx].strftime("%Y-%m-%d"),
        end=df["trade_date"].iloc[end_idx].strftime("%Y-%m-%d"),
        support=support,
        resistance=resistance,
        height=round(resistance - support, 2),
        duration_days=end_idx - start_idx + 1,
        preceding_trend=preceding_trend,
        found=True,
        environment_quality="wyckoff_viable",
    )


class OfflineAlgorithmTests(unittest.TestCase):
    def test_standard_accumulation_events(self):
        df = load_fixture("standard_accumulation.csv")
        tr = tr_from_fixture(
            df, 20, 44, support=9.55, resistance=11.5,
            preceding_trend=TrendDirection.DOWNTREND.value,
        )

        event_types = [e.type for e in identify_events(df, tr)]

        self.assertIn("PS", event_types)
        self.assertIn("SC", event_types)
        self.assertIn("AR", event_types)
        self.assertIn("ST", event_types)
        self.assertIn("SPRING", event_types)
        self.assertIn("SOS", event_types)

    def test_standard_distribution_events(self):
        df = load_fixture("standard_distribution.csv")
        tr = tr_from_fixture(
            df, 20, 44, support=12.3, resistance=14.0,
            preceding_trend=TrendDirection.UPTREND.value,
        )

        event_types = [e.type for e in identify_events(df, tr)]

        self.assertIn("BC", event_types)
        self.assertIn("UT", event_types)
        self.assertIn("SOW", event_types)
        self.assertIn("LPSY", event_types)

    def test_failed_breakout_invalidation(self):
        df = load_fixture("failed_breakout.csv")
        tr = tr_from_fixture(
            df, 20, 44, support=9.4, resistance=11.5,
            preceding_trend=TrendDirection.DOWNTREND.value,
        )
        current_price = float(df["close"].iloc[-1])
        phase = PhaseResult(current=Phase.MARKUP.value)

        invalidation = assess_invalidation(phase, tr, [], current_price)
        triggered, new_phase = check_invalidation_triggered(
            invalidation, current_price, phase.current,
        )

        self.assertEqual(invalidation.price, tr.resistance)
        self.assertTrue(triggered)
        self.assertEqual(new_phase, Phase.FAILED_ACCUMULATION.value)

    def test_no_tr_fixture_has_no_trading_range(self):
        df = load_fixture("no_tr.csv")
        trend = identify_trend(df)

        tr = detect_trading_range(df, trend)

        self.assertFalse(tr.found)

    def test_trend_continuation_fixture_is_trending_with_range(self):
        df = load_fixture("trend_continuation.csv")
        trend = identify_trend(df)
        env = classify_environment(df, trend)
        tr = detect_trading_range(df, trend)

        self.assertEqual(trend.direction, TrendDirection.UPTREND.value)
        self.assertEqual(tr.preceding_trend, TrendDirection.UPTREND.value)
        self.assertTrue(env.environment in {"trending", "trading_range"})
        self.assertTrue(tr.found)

    def test_volume_contraction_fixture_declines_inside_tr(self):
        df = load_fixture("volume_contraction.csv")
        tr = tr_from_fixture(
            df, 20, 69, support=10.2, resistance=11.4,
            preceding_trend=TrendDirection.DOWNTREND.value,
        )

        features = compute_volume_features(df, tr, [])

        self.assertEqual(features.volume_trend, "declining")
        self.assertLess(features.avg_volume_ratio_tr, 1.2)


if __name__ == "__main__":
    unittest.main()
