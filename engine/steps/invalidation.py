"""Step 7: Invalidation Rules.

输入: PhaseResult + TRResult + events + 当前价格
输出: InvalidationResult — 失效价位、原因、规则、距离
"""

import pandas as pd

from engine.types import PhaseResult, TRResult, WyckoffEvent, InvalidationResult, Phase


def _find_event(events: list[WyckoffEvent], event_type: str) -> WyckoffEvent | None:
    """Find first event of given type, or None."""
    return next((e for e in events if e.type == event_type), None)


def assess_invalidation(
    phase: PhaseResult,
    tr: TRResult,
    events: list[WyckoffEvent],
    current_price: float,
) -> InvalidationResult:
    """评估失效规则."""

    if not tr.found or phase.current == Phase.AMBIGUOUS.value:
        return InvalidationResult(status="no_structure")

    event_types = [e.type for e in events]
    event_map = {e.type: e for e in events}
    current = phase.current

    # FAILED_ACCUMULATION: same as ACCUMULATION
    if current == Phase.FAILED_ACCUMULATION.value and "SPRING" in event_types:
        spr = event_map["SPRING"]
        inv_price = spr.price
        reason = "吸筹失败"
        rule = f"吸筹已失败, 最终防线 Spring 低点 {inv_price}"

    # FAILED_REDISTRIBUTION: same as DISTRIBUTION
    elif current == Phase.FAILED_REDISTRIBUTION.value and "UTAD" in event_types:
        utad = event_map["UTAD"]
        inv_price = utad.price
        reason = "派发失败"
        rule = f"派发已失败, 最终防线 UTAD 高点 {inv_price}"

    # ACCUMULATION: 失效价 = Spring 低点
    elif current == Phase.ACCUMULATION.value and "SPRING" in event_types:
        spr = event_map["SPRING"]
        inv_price = spr.price
        reason = "Spring 失效"
        rule = f"收盘跌破 Spring 低点 {inv_price}"

    # MARKUP: 失效价 = TR 顶部 (突破位)
    elif current == Phase.MARKUP.value:
        inv_price = tr.resistance  # 跌回 TR 内
        reason = "假突破"
        rule = f"收盘跌回 TR 内 (阻力 {inv_price})"

    # DISTRIBUTION: 失效价 = UTAD 高点
    elif current == Phase.DISTRIBUTION.value and "UTAD" in event_types:
        utad = event_map["UTAD"]
        inv_price = utad.price
        reason = "UTAD 失效"
        rule = f"收盘突破 UTAD 高点 {inv_price}"

    # MARKDOWN: 失效价 = TR 底部 (跌破位)
    elif current == Phase.MARKDOWN.value:
        inv_price = tr.support  # 涨回 TR 内
        reason = "假跌破"
        rule = f"收盘涨回 TR 内 (支撑 {inv_price})"

    # 默认: Support/Resistance
    elif current in (Phase.ACCUMULATION.value, Phase.TR.value):
        inv_price = tr.support
        reason = "支撑跌破"
        rule = f"收盘跌破支撑 {inv_price}"
    else:
        # Non-Wyckoff: use TR midpoint as invalidation (not resistance itself)
        # so trigger (resistance) ≠ invalidation
        midpoint = (tr.support + tr.resistance) / 2
        if current_price > tr.resistance:
            # Price above resistance → invalidation is resistance (fall back in)
            inv_price = tr.resistance
            reason = "跌回区间"
            rule = f"收盘跌回阻力 {inv_price} 以下"
        elif current_price < tr.support:
            # Price below support → invalidation is support (recover back)
            inv_price = tr.support
            reason = "涨回区间"
            rule = f"收盘涨回支撑 {inv_price} 以上"
        elif current_price >= midpoint:
            inv_price = tr.support
            reason = "支撑跌破"
            rule = f"收盘跌破支撑 {inv_price}"
        else:
            inv_price = tr.resistance
            reason = "阻力突破"
            rule = f"收盘突破阻力 {inv_price}"

    # BC invalidation: if price makes higher highs after BC, BC is invalid
    if current in (Phase.DISTRIBUTION.value, Phase.MARKDOWN.value) and "BC" in event_types:
        bc = event_map["BC"]
        if phase.current == Phase.DISTRIBUTION.value:
            # Set BC invalidation as the primary rule
            inv_price = bc.price
            reason = "BC 失效创新高"
            rule = f"BC 价位 {bc.price}, 若价格持续创新高则 BC 失效"

    # 距离百分比
    if current_price > 0 and inv_price > 0:
        distance_pct = ((current_price - inv_price) / current_price) * 100
    else:
        distance_pct = 0.0

    # 时间衰减
    remaining = max(180 - tr.duration_days, 0)

    return InvalidationResult(
        price=round(inv_price, 2),
        reason=reason,
        rule=rule,
        distance_pct=round(distance_pct, 1),
        status="active",
        days_in_tr=tr.duration_days,
        decay_threshold=180,
        remaining=remaining,
    )


def check_invalidation_triggered(
    inv: InvalidationResult,
    current_price: float,
    current_phase: str,
) -> tuple[bool, str]:
    """Check if the invalidation price has been breached.

    Returns (triggered, new_phase_if_triggered).
    """
    if inv.price <= 0 or current_price <= 0:
        return False, ""

    # Accumulation-side failures: price falls below invalidation
    if inv.reason in ("Spring 失效", "假突破", "支撑跌破"):
        if current_price < inv.price:
            return True, Phase.FAILED_ACCUMULATION.value

    # Distribution-side failures: price rises above invalidation
    if inv.reason in ("UTAD 失效", "假跌破", "阻力突破"):
        if current_price > inv.price:
            return True, Phase.FAILED_REDISTRIBUTION.value

    # BC invalidation: higher highs after BC invalidate distribution
    if inv.reason == "BC 失效创新高":
        if current_price > inv.price:
            return True, Phase.NON_WYCKOFF_RANGE.value

    return False, ""
