"""L1 Feature Extraction: Follow-Through Features.

Measures post-breakout behavior:
- Follow-through quality (% move after breakout)
- Failed breakout detection
- Support reclaim after breakdown
- Continuation strength (directional persistence)
"""

import pandas as pd

from engine.types import FollowThroughFeatures, TRResult, WyckoffEvent, PhaseResult


def compute_follow_through(
    df: pd.DataFrame,
    tr: TRResult,
    events: list[WyckoffEvent],
    phase: PhaseResult,
) -> FollowThroughFeatures:
    """Extract follow-through features from post-TR price action."""
    if df.empty or not tr.found:
        return FollowThroughFeatures()

    df = df.copy()

    # Find breakout bar: first bar after TR end
    post_tr = df[df["trade_date"] > tr.end]
    if post_tr.empty:
        return FollowThroughFeatures()

    breakout_bar = post_tr.iloc[0]
    breakout_price = float(breakout_bar["close"])
    breakout_idx = breakout_bar.name if hasattr(breakout_bar, "name") else 0
    bars_since = len(post_tr)

    # Determine breakout direction
    midpoint = (tr.support + tr.resistance) / 2
    is_upward = breakout_price > midpoint

    # 1. Post-breakout follow-through: % move over next 10 bars
    follow_window = post_tr.iloc[1:11]  # bars after breakout
    if not follow_window.empty:
        end_price = float(follow_window.iloc[-1]["close"])
        if is_upward:
            followthrough = (end_price - breakout_price) / breakout_price * 100
        else:
            followthrough = (breakout_price - end_price) / breakout_price * 100
    else:
        followthrough = 0.0

    # 2. Failed breakout: broke out but returned within TR in 5 bars
    failed = False
    check_window = post_tr.iloc[1:6]
    if not check_window.empty:
        if is_upward:
            # Upward breakout failed if price fell back below resistance
            failed = bool((check_window["close"] < tr.resistance).any())
        else:
            # Downward breakout failed if price rose back above support
            failed = bool((check_window["close"] > tr.support).any())

    # 3. Support reclaim: after breakdown, price reclaimed support
    reclaim = False
    if not is_upward and not check_window.empty:
        reclaim = bool((check_window["close"] > tr.support).any())

    # 4. Continuation strength: bars closing in breakout direction / total
    if not post_tr.empty:
        if is_upward:
            direction_bars = int((post_tr["close"] > post_tr["open"]).sum())
        else:
            direction_bars = int((post_tr["close"] < post_tr["open"]).sum())
        continuation = direction_bars / len(post_tr)
    else:
        continuation = 0.0

    return FollowThroughFeatures(
        post_breakout_followthrough=round(followthrough, 2),
        failed_breakout=failed,
        support_reclaim=reclaim,
        continuation_strength=round(continuation, 2),
        bars_since_breakout=bars_since,
    )
