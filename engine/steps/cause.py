"""Step 5: Estimate Cause.

输入: TRResult + events + 日 K 线成交量
输出: CauseResult — 区间宽度、时间因子、量能质量
"""

import numpy as np
import pandas as pd

from engine.types import TRResult, WyckoffEvent, CauseResult, Phase


def estimate_cause(tr: TRResult, events: list, df: pd.DataFrame, phase=None) -> CauseResult:
    """用三维度量化 Cause: 区间宽度 × 时间因子 × 量能质量."""

    if not tr.found:
        return CauseResult()

    # ① Range Width
    range_width_pct = (tr.height / tr.support) * 100 if tr.support > 0 else 0

    # ② Duration Factor
    duration = tr.duration_days
    duration_factor = np.log(max(duration / 30, 1)) + 1

    # ③ Volume Quality (0~1)
    vol_quality = 0.0
    event_types = [e.type for e in events]

    tr_df = df[(df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)]
    avg_vol = df["vol"].rolling(20).mean().mean()

    if tr_df.empty or avg_vol <= 0:
        vol_quality = 0.5  # 默认中等
    else:
        # 下跌末期缩量 (+0.3)
        pre_tr = df[df["trade_date"] < tr.start].tail(10)
        if not pre_tr.empty and pre_tr["vol"].mean() < avg_vol * 0.7:
            vol_quality += 0.3

        # SC 放量 (+0.2)
        if "SC" in event_types:
            vol_quality += 0.2

        # TR 内量能递减 (+0.2)
        if len(tr_df) >= 20:
            first_half = tr_df.iloc[:len(tr_df) // 2]["vol"].mean()
            second_half = tr_df.iloc[len(tr_df) // 2:]["vol"].mean()
            if second_half < first_half * 0.85:
                vol_quality += 0.2

        # SPRING 缩量 (+0.2)
        if "SPRING" in event_types:
            spr = next(e for e in events if e.type == "SPRING")
            if not spr.volume_spike:
                vol_quality += 0.2

        # SOS 放量 (+0.1)
        if "SOS" in event_types:
            sos = next(e for e in events if e.type == "SOS")
            if sos.volume_spike:
                vol_quality += 0.1

        vol_quality = min(vol_quality, 1.0)

    # Floor: any TR with data gets minimum 0.2 quality
    if vol_quality < 0.2 and tr_df is not None and not tr_df.empty:
        vol_quality = 0.2

    target_strength = (range_width_pct / 100) * duration_factor * vol_quality

    return CauseResult(
        range_width_pct=round(range_width_pct, 2),
        duration_days=duration,
        duration_factor=round(duration_factor, 2),
        volume_quality=round(vol_quality, 2),
        target_strength=round(target_strength, 4),
    )
