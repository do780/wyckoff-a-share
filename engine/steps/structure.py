"""L1 Feature Extraction: Structure Features.

Detects swing points, trend structure (HH/HL/LH/LL), compression,
and support/resistance respect behavior.
"""

import pandas as pd

from engine.types import StructureFeatures, TRResult


def compute_structure_features(
    df: pd.DataFrame, tr: TRResult,
) -> StructureFeatures:
    """Extract swing structure and compression features."""
    if df.empty or len(df) < 10:
        return StructureFeatures()

    df = df.copy()

    # 1. Swing detection: 5-bar pivot highs and lows
    swing_highs = []
    swing_lows = []
    window = 2

    for i in range(window, len(df) - window):
        high_slice = df["high"].iloc[i - window : i + window + 1]
        low_slice = df["low"].iloc[i - window : i + window + 1]
        row = df.iloc[i]

        if row["high"] == high_slice.max():
            swing_highs.append((row["trade_date"].strftime("%Y-%m-%d"), float(row["high"])))
        if row["low"] == low_slice.min():
            swing_lows.append((row["trade_date"].strftime("%Y-%m-%d"), float(row["low"])))

    # 2. Trend structure: compare last 3 swing points
    higher_highs = False
    higher_lows = False
    lower_highs = False
    lower_lows = False

    if len(swing_highs) >= 3:
        last3 = swing_highs[-3:]
        higher_highs = last3[2][1] > last3[1][1] > last3[0][1]
        lower_highs = last3[2][1] < last3[1][1] < last3[0][1]

    if len(swing_lows) >= 3:
        last3 = swing_lows[-3:]
        higher_lows = last3[2][1] > last3[1][1] > last3[0][1]
        lower_lows = last3[2][1] < last3[1][1] < last3[0][1]

    # 3. Compression: current 20-bar range < 70% of earlier 20-bar range
    compression_detected = False
    compression_ratio = 0.0
    if len(df) >= 40:
        recent_range = df["high"].iloc[-20:].max() - df["low"].iloc[-20:].min()
        earlier_range = df["high"].iloc[-40:-20].max() - df["low"].iloc[-40:-20].min()
        if earlier_range > 0:
            compression_ratio = float(recent_range / earlier_range)
            compression_detected = compression_ratio < 0.7

    # 4. Support/resistance touch counts (within TR if available)
    support_respect = 0
    resistance_rejection = 0

    if tr.found:
        tr_mask = (df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)
        tr_df = df[tr_mask]
        if not tr_df.empty:
            support_respect = int((tr_df["low"] <= tr.support * 1.01).sum())
            resistance_rejection = int((tr_df["high"] >= tr.resistance * 0.99).sum())

    return StructureFeatures(
        swing_highs=swing_highs,
        swing_lows=swing_lows,
        higher_highs=bool(higher_highs),
        higher_lows=bool(higher_lows),
        lower_highs=bool(lower_highs),
        lower_lows=bool(lower_lows),
        compression_detected=bool(compression_detected),
        compression_ratio=round(compression_ratio, 3),
        support_respect_count=support_respect,
        resistance_rejection_count=resistance_rejection,
    )
