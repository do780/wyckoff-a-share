"""L1 Feature Extraction: Volume Features.

Computes volume characteristics within and around the trading range:
- Climactic volume dates (vol > 3x 20-day MA)
- Volume trend (declining/stable/rising via linear regression)
- Breakout volume expansion
- Effort vs result ratio
- TR volume ratio vs overall average
"""

import numpy as np
import pandas as pd

from engine.types import VolumeFeatures, TRResult, WyckoffEvent


def compute_volume_features(
    df: pd.DataFrame, tr: TRResult, events: list[WyckoffEvent],
) -> VolumeFeatures:
    """Extract volume features from OHLCV data and TR context."""
    if df.empty or not tr.found:
        return VolumeFeatures()

    df = df.copy()
    df["vol_ma20"] = df["vol"].rolling(20).mean()

    # TR period data
    tr_mask = (df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)
    tr_df = df[tr_mask]
    if tr_df.empty:
        return VolumeFeatures()

    avg_vol_overall = df["vol_ma20"].mean()
    if avg_vol_overall <= 0:
        return VolumeFeatures()

    # 1. Climactic volume dates: vol > 3x 20-day MA within TR
    climactic_dates = []
    for _, row in tr_df.iterrows():
        ma = row.get("vol_ma20", 0)
        if ma and ma > 0 and row["vol"] > ma * 3.0:
            climactic_dates.append(row["trade_date"].strftime("%Y-%m-%d"))

    # 2. Volume trend: linear regression slope of vol over TR period
    vols = tr_df["vol"].values.astype(float)
    if len(vols) >= 5:
        x = np.arange(len(vols), dtype=float)
        slope = float(np.polyfit(x, vols, 1)[0])
        # Normalize slope by mean volume
        mean_vol = vols.mean()
        norm_slope = slope / mean_vol if mean_vol > 0 else 0.0
        if norm_slope < -0.01:
            volume_trend = "declining"
        elif norm_slope > 0.01:
            volume_trend = "rising"
        else:
            volume_trend = "stable"
    else:
        volume_trend = "stable"

    # 3. Breakout volume expansion: vol on breakout bar / 20-day MA vol
    breakout_expansion = 0.0
    # Find breakout: first bar after TR end that moves decisively
    post_tr = df[df["trade_date"] > tr.end]
    if not post_tr.empty:
        breakout_bar = post_tr.iloc[0]
        ma_val = breakout_bar.get("vol_ma20", 0)
        if ma_val and ma_val > 0:
            breakout_expansion = float(breakout_bar["vol"] / ma_val)

    # 4. Effort vs result: total TR volume / TR height (normalized)
    total_vol_tr = float(tr_df["vol"].sum())
    tr_height = tr.height if tr.height > 0 else 1.0
    effort_vs_result = total_vol_tr / tr_height if tr_height > 0 else 0.0
    # Normalize by dividing by avg_vol * duration
    duration = len(tr_df)
    if avg_vol_overall > 0 and duration > 0:
        effort_vs_result = effort_vs_result / (avg_vol_overall * duration)

    # 5. TR volume ratio: mean vol in TR / mean vol overall
    avg_vol_tr = float(tr_df["vol"].mean())
    avg_vol_ratio = avg_vol_tr / avg_vol_overall if avg_vol_overall > 0 else 0.0

    return VolumeFeatures(
        climactic_volume_dates=climactic_dates,
        volume_trend=volume_trend,
        breakout_volume_expansion=round(breakout_expansion, 2),
        effort_vs_result=round(effort_vs_result, 4),
        avg_volume_ratio_tr=round(avg_vol_ratio, 2),
    )
