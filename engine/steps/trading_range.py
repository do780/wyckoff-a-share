"""Step 2: Detect Trading Range.

输入: 日 K 线 + TrendResult
输出: TRResult — TR 区间、Support/Resistance、持续时间、quality
"""

import numpy as np
import pandas as pd

from engine.types import TRResult, TrendDirection


def detect_trading_range(df: pd.DataFrame, trend_result=None, current_price: float = 0.0) -> TRResult:
    """检测最近的横盘区间 (Trading Range).

    TR 定义: 区间宽度 < 3x ATR(20), 持续 > 30 交易日.
    取最近的一个 TR.
    """
    if df.empty or len(df) < 60:
        return TRResult()

    df = df.copy()

    # 计算 ATR(20)
    df["tr1"] = df["high"] - df["low"]
    df["tr2"] = (df["high"] - df["close"].shift(1)).abs()
    df["tr3"] = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = df[["tr1", "tr2", "tr3"]].max(axis=1)
    df["atr20"] = df["tr"].rolling(20).mean()

    # 滚动窗口检测 TR
    window = 20
    min_duration = 20
    atr_mult = 5.0

    # 标记每个窗口是否为 TR
    is_tr = []
    for i in range(window, len(df) + 1):
        segment = df.iloc[i - window:i]
        high = segment["high"].max()
        low = segment["low"].min()
        atr = segment["atr20"].iloc[-1]
        if pd.isna(atr) or atr <= 0:
            is_tr.append(False)
            continue
        range_width = high - low
        is_tr.append(range_width < atr * atr_mult)

    # 找连续的 TR 区间 (最长的, 最近的)
    best_start = -1
    best_len = 0
    cur_start = -1
    cur_len = 0

    for i, val in enumerate(is_tr):
        if val:
            if cur_start == -1:
                cur_start = i
            cur_len += 1
        else:
            if cur_len >= min_duration and cur_len >= best_len:
                best_start = cur_start
                best_len = cur_len
            cur_start = -1
            cur_len = 0

    # 检查最后一段
    if cur_len >= min_duration and cur_len >= best_len:
        best_start = cur_start
        best_len = cur_len

    if best_start == -1:
        return TRResult()

    # 连续窗口 j 覆盖原始 K 线 [j, j + window)，合并后需包含最后一个窗口尾部。
    tr_start_idx = best_start
    tr_end_idx = min(len(df), best_start + best_len + window - 1)
    tr_data = df.iloc[tr_start_idx:tr_end_idx]

    support = float(tr_data["low"].min())
    resistance = float(tr_data["high"].max())
    height = resistance - support

    start_date = tr_data["trade_date"].iloc[0].strftime("%Y-%m-%d")
    end_date = tr_data["trade_date"].iloc[-1].strftime("%Y-%m-%d")

    # TR 前的趋势 — 优先用 trend_result, 回退到 TR 前 30 日数据判断
    preceding = TrendDirection.NEUTRAL.value
    if trend_result and trend_result.direction != TrendDirection.NEUTRAL.value:
        preceding = trend_result.direction
    else:
        pre_window = min(30, tr_start_idx)
        pre_tr = df.iloc[max(0, tr_start_idx - pre_window):tr_start_idx]
        if len(pre_tr) >= 5:
            price_change = (pre_tr["close"].iloc[-1] - pre_tr["close"].iloc[0]) / pre_tr["close"].iloc[0]
            if price_change < -0.03:
                preceding = TrendDirection.DOWNTREND.value
            elif price_change > 0.03:
                preceding = TrendDirection.UPTREND.value

    # Quality validation
    avg_vol = df["vol"].rolling(20).mean().iloc[-1]
    quality = _validate_tr_quality(tr_data, avg_vol, support, resistance)

    # Range metrics
    range_width_pct = (height / support) * 100 if support > 0 else 0.0

    range_position = 0.0
    if current_price > 0 and height > 0:
        range_position = (current_price - support) / height
        range_position = max(0.0, min(1.0, range_position))

    # Volatility contraction: second-half ATR < first-half ATR * 0.8
    volatility_contraction = False
    if len(tr_data) >= 10:
        half = len(tr_data) // 2
        first_half_atr = tr_data["atr20"].iloc[:half].mean()
        second_half_atr = tr_data["atr20"].iloc[half:].mean()
        if first_half_atr > 0 and not pd.isna(second_half_atr):
            volatility_contraction = bool(second_half_atr < first_half_atr * 0.8)

    return TRResult(
        start=start_date,
        end=end_date,
        support=round(support, 2),
        resistance=round(resistance, 2),
        height=round(height, 2),
        duration_days=len(tr_data),
        preceding_trend=preceding,
        found=True,
        environment_quality=quality,
        range_width_pct=round(range_width_pct, 2),
        range_position=round(range_position, 2),
        volatility_contraction=volatility_contraction,
    )


def _validate_tr_quality(
    tr_data: pd.DataFrame, avg_vol: float,
    support: float, resistance: float,
) -> str:
    """Validate TR quality for Wyckoff analysis.

    Returns 'wyckoff_viable', 'marginal', or 'noise'.
    """
    if tr_data.empty:
        return "noise"

    height = resistance - support
    if height <= 0:
        return "noise"

    # Count touches: bars with low within 1% of support
    support_touches = (tr_data["low"] <= support * 1.01).sum()
    # Count touches: bars with high within 1% of resistance
    resistance_touches = (tr_data["high"] >= resistance * 0.99).sum()

    # Volume spike check: at least one bar with volume > 1.5x average
    has_volume_spike = False
    if avg_vol > 0:
        has_volume_spike = bool((tr_data["vol"] > avg_vol * 1.5).any())

    # Drift check: price shouldn't drift persistently in one direction
    first_quarter = tr_data.iloc[:len(tr_data) // 4]
    last_quarter = tr_data.iloc[-len(tr_data) // 4:]
    if len(first_quarter) > 0 and len(last_quarter) > 0:
        drift = (last_quarter["close"].mean() - first_quarter["close"].mean()) / height
        has_drift = abs(drift) > 0.5
    else:
        has_drift = False

    # Wyckoff viable: clear touches + volume spike + no drift
    if support_touches >= 3 and resistance_touches >= 3 and has_volume_spike and not has_drift:
        return "wyckoff_viable"

    # Marginal: meets basic criteria but lacks clarity
    if support_touches >= 2 and resistance_touches >= 2:
        return "marginal"

    return "noise"
