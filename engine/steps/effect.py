"""Step 6: Project Effect.

输入: PhaseResult + CauseResult + TRResult + 当前价格
输出: EffectResult — 保守/中性/激进目标价
"""

import numpy as np
import pandas as pd

from engine.types import PhaseResult, CauseResult, TRResult, EffectResult, Phase


def project_effect(
    phase: PhaseResult,
    cause: CauseResult,
    tr: TRResult,
    current_price: float,
    df: pd.DataFrame = None,
) -> EffectResult:
    """基于 Cause and Effect 投射目标价.

    当价格超过原目标时，基于 ATR 动态延伸目标。
    """

    if not tr.found or cause.target_strength == 0:
        return EffectResult(current_price=current_price)

    is_accumulation = phase.current in (
        Phase.ACCUMULATION.value,
        Phase.MARKUP.value,
    )
    is_non_wyckoff = phase.current in (
        Phase.TREND_CONTINUATION_CONSOLIDATION.value,
        Phase.NON_WYCKOFF_RANGE.value,
    )

    if is_accumulation:
        breakout_price = tr.resistance
        direction = 1
    elif is_non_wyckoff:
        midpoint = (tr.support + tr.resistance) / 2
        if current_price >= midpoint:
            breakout_price = tr.resistance
            direction = 1
        else:
            breakout_price = tr.support
            direction = -1
    else:
        breakout_price = tr.support
        direction = -1

    range_height = tr.height
    strength = cause.target_strength

    simple_target = breakout_price + direction * range_height
    conservative = breakout_price + direction * range_height * strength * 0.5
    moderate = breakout_price + direction * range_height * strength * 1.0
    aggressive = breakout_price + direction * range_height * strength * 1.5

    # 当价格超过原目标时，基于 ATR 动态延伸
    extended = False
    if direction == 1 and current_price > aggressive:
        extended = True
    elif direction == -1 and current_price < aggressive:
        extended = True

    if extended and df is not None and len(df) >= 20:
        atr = _compute_atr(df)
        if atr > 0:
            if direction == 1:
                conservative = current_price + atr * 1.0
                moderate = current_price + atr * 2.0
                aggressive = current_price + atr * 3.0
            else:
                conservative = current_price - atr * 1.0
                moderate = current_price - atr * 2.0
                aggressive = current_price - atr * 3.0
            # Progress is based on new moderate from new base
            breakout_price = current_price
            range_height = atr

    # 进度百分值
    if direction == 1:
        if current_price <= breakout_price:
            progress_pct = 0.0
        elif moderate > breakout_price:
            progress_pct = ((current_price - breakout_price) / (moderate - breakout_price)) * 100
        else:
            progress_pct = 0.0
    elif direction == -1:
        if current_price >= breakout_price:
            progress_pct = 0.0
        elif moderate < breakout_price:
            progress_pct = ((breakout_price - current_price) / (breakout_price - moderate)) * 100
        else:
            progress_pct = 0.0
    else:
        progress_pct = 0.0

    progress_pct = max(min(progress_pct, 100.0), 0.0)

    return EffectResult(
        breakout_price=round(breakout_price, 2),
        range_height=round(range_height, 2),
        simple_target=round(simple_target, 2),
        conservative=round(conservative, 2),
        moderate=round(moderate, 2),
        aggressive=round(aggressive, 2),
        current_price=round(current_price, 2),
        progress_pct=round(progress_pct, 1),
    )


def _compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Compute ATR from OHLCV DataFrame."""
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ),
    )
    if len(tr) < period:
        return float(df["close"].std())
    return float(np.mean(tr[-period:]))
