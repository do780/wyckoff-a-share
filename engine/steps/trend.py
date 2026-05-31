"""Step 1: Identify Dominant Trend.

输入: 日 K 线 (OHLCV)
输出: TrendResult — 趋势方向、SMA60 斜率、强度
"""

import numpy as np
import pandas as pd

from engine.types import TrendResult, TrendDirection, TrendStrength


def identify_trend(df: pd.DataFrame) -> TrendResult:
    if df.empty or len(df) < 60:
        return TrendResult()

    df = df.copy()
    df["sma60"] = df["close"].rolling(60).mean()
    df = df.dropna(subset=["sma60"])

    if len(df) < 2:
        return TrendResult()

    # SMA60 斜率 (每日变化率的均值)
    sma = df["sma60"].values
    slope = (sma[-1] - sma[0]) / len(sma)

    # 价格相对 SMA60
    last_close = df["close"].iloc[-1]
    last_sma = df["sma60"].iloc[-1]
    price_vs_sma = "above" if last_close > last_sma else "below"

    # 趋势方向 — hierarchical: broad slope overrides local price position
    if slope > 0 and price_vs_sma == "above":
        direction = TrendDirection.UPTREND.value
    elif slope < 0 and price_vs_sma == "below":
        direction = TrendDirection.DOWNTREND.value
    elif slope > 0 and price_vs_sma == "below":
        # Price pulled below SMA60 but broad structure still rising — pullback, not downtrend
        direction = TrendDirection.NEUTRAL.value
    elif slope < 0 and price_vs_sma == "above":
        # Price rallied above SMA60 but broad structure still falling — bounce, not uptrend
        direction = TrendDirection.NEUTRAL.value
    else:
        direction = TrendDirection.NEUTRAL.value

    # 趋势持续天数 (连续在 SMA 同一侧)
    duration = 0
    for i in range(len(df) - 1, -1, -1):
        if (direction == TrendDirection.UPTREND.value and df["close"].iloc[i] > df["sma60"].iloc[i]) or \
           (direction == TrendDirection.DOWNTREND.value and df["close"].iloc[i] < df["sma60"].iloc[i]):
            duration += 1
        else:
            break

    # 趋势强度
    abs_slope_pct = abs(slope / last_sma) * 100 if last_sma > 0 else 0
    if abs_slope_pct > 0.15:
        strength = TrendStrength.STRONG.value
    elif abs_slope_pct > 0.05:
        strength = TrendStrength.MODERATE.value
    else:
        strength = TrendStrength.WEAK.value

    # EMA slopes
    ema20_slope = _compute_ema_slope(df, 20)
    ema60_slope = _compute_ema_slope(df, 60)

    # Swing structure: 5-bar pivot detection
    swing_structure = _detect_swing_structure(df)

    return TrendResult(
        direction=direction,
        sma60_slope=round(slope, 4),
        price_vs_sma=price_vs_sma,
        duration_days=duration,
        strength=strength,
        ema20_slope=round(ema20_slope, 4),
        ema60_slope=round(ema60_slope, 4),
        swing_structure=swing_structure,
    )


def _compute_ema_slope(df: pd.DataFrame, period: int) -> float:
    """Compute EMA slope (daily change rate)."""
    ema = df["close"].ewm(span=period, adjust=False).mean()
    if len(ema) < 2:
        return 0.0
    values = ema.values
    return (values[-1] - values[0]) / len(values)


def _detect_swing_structure(df: pd.DataFrame) -> str:
    """Detect HH-HL, LH-LL, or mixed from 5-bar pivot highs/lows."""
    window = 2
    swing_highs = []
    swing_lows = []

    highs = df["high"].values
    lows = df["low"].values

    for i in range(window, len(df) - window):
        # Pivot high
        if highs[i] == max(highs[i - window : i + window + 1]):
            swing_highs.append((i, highs[i]))
        # Pivot low
        if lows[i] == min(lows[i - window : i + window + 1]):
            swing_lows.append((i, lows[i]))

    # Need at least 2 of each to determine structure
    hh_hl = False
    lh_ll = False

    if len(swing_highs) >= 2:
        hh_hl = swing_highs[-1][1] > swing_highs[-2][1]
        lh_ll = swing_highs[-1][1] < swing_highs[-2][1]

    if len(swing_lows) >= 2:
        hh_hl = hh_hl and swing_lows[-1][1] > swing_lows[-2][1]
        lh_ll = lh_ll and swing_lows[-1][1] < swing_lows[-2][1]

    if hh_hl:
        return "HH-HL"
    elif lh_ll:
        return "LH-LL"
    else:
        return "mixed"
