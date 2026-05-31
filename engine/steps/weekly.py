"""Weekly Context Analysis.

Simplified weekly analysis: trend direction, phase label, risk level.
Uses shorter lookback windows appropriate for ~50-100 weekly bars.
"""

import numpy as np
import pandas as pd

from engine.types import WeeklyContext


def analyze_weekly(df_weekly: pd.DataFrame) -> WeeklyContext:
    """Analyze weekly OHLCV data and return context labels.

    Input: weekly DataFrame with columns trade_date, open, high, low, close, vol.
    Output: WeeklyContext with phase/trend/risk labels.
    """
    if df_weekly.empty or len(df_weekly) < 10:
        return WeeklyContext()

    df = df_weekly.copy()

    # Ensure trade_date column exists
    if "trade_date" not in df.columns and df.index.name == "trade_date":
        df = df.reset_index()

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    vol = df["vol"].values if "vol" in df.columns else None

    # --- Trend: SMA20 slope + price position ---
    trend_dir, trend_strength = _compute_weekly_trend(close)

    # --- ADX(10) for weekly (shorter period for fewer bars) ---
    adx = _compute_adx(high, low, close, period=10)

    # --- TR detection (simplified) ---
    support, resistance, tr_found, preceding = _detect_weekly_tr(close, high, low, df)

    # --- Phase classification ---
    phase = _classify_phase(trend_dir, adx, tr_found, preceding, close, support, resistance)

    # --- Trend label ---
    trend_label = _make_trend_label(trend_dir, trend_strength, adx)

    # --- Risk assessment ---
    risk = _assess_risk(adx, close, vol)

    # Range position for support/resistance
    range_position = 0.0
    if tr_found and resistance > support:
        range_position = (close[-1] - support) / (resistance - support)

    return WeeklyContext(
        phase=phase,
        trend=trend_label,
        risk=risk,
        adx=round(adx, 1),
        support=round(support, 2) if support > 0 else 0.0,
        resistance=round(resistance, 2) if resistance > 0 else 0.0,
        trend_direction=trend_dir,
        trend_strength=trend_strength,
    )


def _compute_weekly_trend(close: np.ndarray) -> tuple[str, str]:
    """Compute trend direction and strength from weekly close prices."""
    n = len(close)
    if n < 10:
        return "neutral", "weak"

    # SMA20 or shorter
    sma_len = min(20, n // 2)
    sma = np.convolve(close, np.ones(sma_len) / sma_len, mode="valid")

    if len(sma) < 5:
        return "neutral", "weak"

    # Slope of SMA
    recent = sma[-5:]
    slope = (recent[-1] - recent[0]) / recent[0] if recent[0] > 0 else 0

    # Price vs SMA
    price = close[-1]
    sma_val = sma[-1]
    above = price > sma_val

    if slope > 0.03 and above:
        strength = "strong" if slope > 0.08 else ("moderate" if slope > 0.05 else "weak")
        return "uptrend", strength
    elif slope < -0.03 and not above:
        strength = "strong" if slope < -0.08 else ("moderate" if slope < -0.05 else "weak")
        return "downtrend", strength
    elif slope > 0.01:
        return "uptrend", "weak"
    elif slope < -0.01:
        return "downtrend", "weak"

    return "neutral", "weak"


def _compute_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10) -> float:
    """Compute ADX from weekly OHLCV arrays with shorter period."""
    n = len(close)
    if n < period + 1:
        return 0.0

    # True Range
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    # Directional movement
    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # Wilder smoothing
    def wilder_smooth(data, p):
        result = np.empty(len(data), dtype=float)
        result[0] = data[0]
        alpha = 1.0 / p
        for i in range(1, len(data)):
            result[i] = result[i - 1] * (1 - alpha) + data[i] * alpha
        return result

    atr_s = wilder_smooth(tr[1:], period)
    plus_di_s = wilder_smooth(plus_dm, period)
    minus_di_s = wilder_smooth(minus_dm, period)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.where(atr_s > 0, 100 * plus_di_s / atr_s, 0.0)
        minus_di = np.where(atr_s > 0, 100 * minus_di_s / atr_s, 0.0)
        dx = np.where(
            (plus_di + minus_di) > 0,
            100 * np.abs(plus_di - minus_di) / (plus_di + minus_di),
            0.0,
        )

    if len(dx) < period:
        return 0.0

    return float(np.mean(dx[-period:]))


def _detect_weekly_tr(close, high, low, df) -> tuple[float, float, bool, str]:
    """Detect trading range in weekly data. Returns (support, resistance, found, preceding_trend)."""
    n = len(close)
    if n < 10:
        return 0.0, 0.0, False, "neutral"

    # Look at last min(30, n) bars for range
    lookback = min(30, n)
    seg_close = close[-lookback:]
    seg_high = high[-lookback:]
    seg_low = low[-lookback:]

    s = float(np.min(seg_low))
    r = float(np.max(seg_high))
    height = r - s

    if height <= 0 or s <= 0:
        return 0.0, 0.0, False, "neutral"

    # Range check: width < 25% of price
    range_pct = (height / s) * 100
    if range_pct > 30:
        # Too wide to be a range — likely trending
        return 0.0, 0.0, False, "neutral"

    # Preceding trend: price change before the range window
    pre_window = min(10, n - lookback)
    if pre_window > 0:
        pre_close = close[-lookback - pre_window:-lookback]
        pre_change = (pre_close[-1] - pre_close[0]) / pre_close[0] if pre_close[0] > 0 else 0
        if pre_change < -0.05:
            preceding = "downtrend"
        elif pre_change > 0.05:
            preceding = "uptrend"
        else:
            preceding = "neutral"
    else:
        preceding = "neutral"

    return s, r, True, preceding


def _classify_phase(trend_dir, adx, tr_found, preceding, close, support, resistance) -> str:
    """Classify weekly phase (Chinese)."""
    if trend_dir == "uptrend" and adx > 20:
        return "上涨"
    elif trend_dir == "downtrend" and adx > 20:
        return "下跌"

    if tr_found:
        price = close[-1]
        if resistance > support:
            pos = (price - support) / (resistance - support)
        else:
            pos = 0.5

        if preceding == "downtrend" or pos < 0.4:
            return "吸筹"
        elif preceding == "uptrend" or pos > 0.6:
            return "派发"
        return "震荡"

    if trend_dir == "uptrend":
        return "上涨"
    elif trend_dir == "downtrend":
        return "下跌"
    return "震荡"


def _make_trend_label(direction, strength, adx) -> str:
    """Make readable trend label (Chinese)."""
    if direction == "uptrend":
        if strength == "strong" or adx > 25:
            return "强势偏多"
        elif strength == "moderate":
            return "偏多"
        return "中性偏多"
    elif direction == "downtrend":
        if strength == "strong" or adx > 25:
            return "强势偏空"
        elif strength == "moderate":
            return "偏空"
        return "中性偏空"
    return "中性"


def _assess_risk(adx, close, vol) -> str:
    """Assess weekly risk level."""
    risk_score = 0

    if adx > 30:
        risk_score += 2
    elif adx > 20:
        risk_score += 1

    # Recent volatility: last 4-week price range
    if len(close) >= 4:
        recent = close[-4:]
        recent_range = (max(recent) - min(recent)) / min(recent) if min(recent) > 0 else 0
        if recent_range > 0.10:
            risk_score += 2
        elif recent_range > 0.05:
            risk_score += 1

    # Volume expansion
    if vol is not None and len(vol) >= 4:
        recent_vol = vol[-4:]
        avg_vol = np.mean(vol[:-4]) if len(vol) > 4 else np.mean(vol)
        if avg_vol > 0 and np.mean(recent_vol) > avg_vol * 1.5:
            risk_score += 1

    if risk_score >= 3:
        return "高"
    elif risk_score >= 1:
        return "中"
    return "低"
