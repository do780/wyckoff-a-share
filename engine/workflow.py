"""Workflow Engine: Wyckoff 分析流水线.

编排 Step 1~7 + environment gate, 合并输出完整 JSON.
One Structure Rule: 只输出一个主结构.
"""

from datetime import datetime

import pandas as pd

from data.fetcher import MarketData
from engine.types import (
    WorkflowOutput, Phase, MarketEnvironment, PhaseResult, ConfidenceLevel,
    ConfidenceAxes,
)
from engine.steps.trend import identify_trend
from engine.steps.environment import classify_environment
from engine.steps.trading_range import detect_trading_range
from engine.steps.events import identify_events, identify_event_candidates
from engine.steps.phase import (
    determine_phase,
    _compute_structure_clarity,
    _compute_directional_bias,
    _compute_wyckoff_validity,
)
from engine.steps.cause import estimate_cause
from engine.steps.effect import project_effect
from engine.steps.invalidation import assess_invalidation, check_invalidation_triggered
from engine.steps.volume import compute_volume_features
from engine.steps.structure import compute_structure_features
from engine.steps.follow_through import compute_follow_through
from engine.steps.weekly import analyze_weekly
from engine.context import build_structural_context
from engine.cache import get_cached, save_cache, clear_old_cache
from analysis.interpreter import generate_context_document
from analysis.llm import reason_with_llm


# ─── Helpers ────────────────────────────────────────────────────────

def _build_confidence_axes(events, trend, tr, df, is_acc_path, current_price) -> ConfidenceAxes:
    """Compute the 3-axis confidence and return a ConfidenceAxes object."""
    structure_clarity = _compute_structure_clarity(events, tr, df, [])
    directional_bias = _compute_directional_bias(trend, tr, events, current_price)
    wyckoff_validity = _compute_wyckoff_validity(events, is_acc_path, tr)
    return ConfidenceAxes(
        structure_clarity=round(structure_clarity, 2),
        directional_bias=round(directional_bias, 2),
        wyckoff_validity=round(wyckoff_validity, 2),
    )


def _compute_raw_confidence(ca: ConfidenceAxes) -> float:
    """Weighted confidence score from 3 axes."""
    return ca.structure_clarity * 0.4 + abs(ca.directional_bias) * 0.3 + ca.wyckoff_validity * 0.3


def _post_process(
    output: WorkflowOutput, df: pd.DataFrame, tr, events, ts_code: str,
    lookback_days: int, enable_llm: bool, use_cache: bool, trailing_direction: int = 0,
) -> WorkflowOutput:
    """Shared post-processing: Steps 5-10 + cache.

    Runs: estimate_cause → project_effect → assess_invalidation →
          check invalidation trigger → auto-expire → trailing stop →
          volume/structure/follow-through features → L2 context →
          L3 context doc → L4 LLM → weekly penalty → cache.
    """
    _run_projection_and_invalidation(output, df, tr, events, trailing_direction)
    _run_l1_features(output, df, tr, events)
    _run_context_layers(output, ts_code, enable_llm)
    _finalize_output(output, ts_code, lookback_days, enable_llm, use_cache)
    return output


def _run_projection_and_invalidation(
    output: WorkflowOutput, df: pd.DataFrame, tr, events, trailing_direction: int,
) -> None:
    """Run cause/effect/invalidation and mutate output in place."""
    phase = output.phase
    current_price = float(df["close"].iloc[-1])

    cause = estimate_cause(tr, events, df, phase)
    output.cause = cause

    effect = project_effect(phase, cause, tr, current_price, df)
    output.effect = effect

    invalidation = assess_invalidation(phase, tr, events, current_price)
    output.invalidation = invalidation
    _apply_invalidation_trigger(output, invalidation, current_price)
    _apply_target_reached_trailing_stop(
        output, invalidation, effect, df, current_price, trailing_direction,
    )


def _apply_invalidation_trigger(output: WorkflowOutput, invalidation, current_price: float) -> None:
    phase = output.phase
    if invalidation.status != "active" or current_price <= 0:
        return

    triggered, new_phase = check_invalidation_triggered(
        invalidation, current_price, phase.current,
    )
    if not triggered:
        return

    invalidation.triggered = True
    invalidation.triggered_phase = new_phase
    phase.previous_phase = phase.current
    phase.current = new_phase
    phase.is_failed = True
    phase.transition_event = f"invalidation_triggered: {invalidation.reason}"
    output.status = "failed"


def _apply_target_reached_trailing_stop(
    output: WorkflowOutput, invalidation, effect, df: pd.DataFrame,
    current_price: float, trailing_direction: int,
) -> None:
    if (invalidation.status != "active"
            or not effect
            or effect.progress_pct < 99.0
            or invalidation.triggered):
        return

    invalidation.status = "expired"
    invalidation.reason = f"{invalidation.reason} (目标已达成)"
    phase = output.phase
    direction = trailing_direction or (
        1 if phase.current in (Phase.MARKUP.value, Phase.ACCUMULATION.value) else -1
    )
    _set_trailing_invalidation(invalidation, df, current_price, direction)


def _run_l1_features(output: WorkflowOutput, df: pd.DataFrame, tr, events) -> None:
    phase = output.phase
    output.volume_features = compute_volume_features(df, tr, events)
    output.structure_features = compute_structure_features(df, tr)
    output.event_candidates = identify_event_candidates(df, tr)
    output.follow_through_features = compute_follow_through(df, tr, events, phase)


def _run_context_layers(output: WorkflowOutput, ts_code: str, enable_llm: bool) -> None:
    structural_ctx = build_structural_context(output)
    output.context_document = generate_context_document(output, structural_ctx)
    if enable_llm:
        output.llm_reasoning = reason_with_llm(output.context_document, ts_code)


def _finalize_output(
    output: WorkflowOutput,
    ts_code: str,
    lookback_days: int,
    enable_llm: bool,
    use_cache: bool,
) -> None:
    _apply_weekly_risk_penalty(output)
    if use_cache:
        save_cache(ts_code, output, lookback_days=lookback_days, enable_llm=enable_llm)


def _make_phase_result(
    current: str, market_env: str, structure_type: str,
    confidence: float, confidence_level: str, ca: ConfidenceAxes,
) -> PhaseResult:
    """Build a PhaseResult with confidence axes."""
    return PhaseResult(
        current=current,
        market_environment=market_env,
        structure_type=structure_type,
        confidence=round(confidence, 2),
        confidence_level=confidence_level,
        confidence_axes=ca,
    )


# ─── Existing helpers (unchanged) ───────────────────────────────────

def _apply_weekly_risk_penalty(output: WorkflowOutput) -> None:
    """降级日线置信度当周线风险为高/中，或日线周线方向矛盾."""
    if not output.weekly_context or not output.phase:
        return
    risk = output.weekly_context.risk
    if risk == "高" and output.phase.confidence > 0.3:
        output.phase.confidence = round(output.phase.confidence * 0.7, 2)
        cl = output.phase.confidence_level
        if cl == ConfidenceLevel.HIGH.value:
            output.phase.confidence_level = ConfidenceLevel.MEDIUM.value
        elif cl == ConfidenceLevel.MEDIUM.value:
            output.phase.confidence_level = ConfidenceLevel.LOW.value
    elif risk == "中" and output.phase.confidence > 0.3:
        output.phase.confidence = round(output.phase.confidence * 0.85, 2)
        cl = output.phase.confidence_level
        if cl == ConfidenceLevel.HIGH.value:
            output.phase.confidence_level = ConfidenceLevel.MEDIUM.value

    # Direction contradiction: daily bullish vs weekly bearish (or vice versa)
    daily = output.phase.current
    weekly = output.weekly_context.phase
    daily_bullish = daily in (Phase.MARKUP.value, Phase.ACCUMULATION.value)
    daily_bearish = daily in (Phase.MARKDOWN.value, Phase.DISTRIBUTION.value)
    weekly_bearish = weekly in ("下跌", "派发")
    weekly_bullish = weekly in ("上涨", "吸筹")
    if (daily_bullish and weekly_bearish) or (daily_bearish and weekly_bullish):
        output.phase.confidence = round(output.phase.confidence * 0.7, 2)
        cl = output.phase.confidence_level
        if cl == ConfidenceLevel.MEDIUM.value:
            output.phase.confidence_level = ConfidenceLevel.LOW.value
        elif cl == ConfidenceLevel.HIGH.value:
            output.phase.confidence_level = ConfidenceLevel.MEDIUM.value

    # Wyckoff validity penalty: low validity → cap confidence
    ca = output.phase.confidence_axes
    if ca and ca.wyckoff_validity <= 0.2 and output.phase.confidence > 0.6:
        output.phase.confidence = round(min(output.phase.confidence, 0.6), 2)
        output.phase.confidence_level = ConfidenceLevel.LOW.value


def _set_trailing_invalidation(invalidation, df, current_price, direction):
    """Set a trailing stop invalidation after original target is reached.

    Uses 5-day low (bullish) or high (bearish) minus/plus 1.5 ATR.
    """
    import numpy as np
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    if len(close) < 20:
        return

    # ATR(14)
    tr_arr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )
    atr = float(np.mean(tr_arr[-14:])) if len(tr_arr) >= 14 else float(np.std(close[-20:]))

    lookback = min(5, len(low))
    if direction == 1:
        recent_low = float(np.min(low[-lookback:]))
        new_price = round(recent_low - atr * 1.5, 2)
        if new_price > 0 and new_price < current_price:
            invalidation.price = new_price
            invalidation.reason = f"追踪止损 (近{lookback}日低点 - 1.5ATR)"
            invalidation.status = "trailing"
            invalidation.rule = "trailing_stop"
            invalidation.distance_pct = round((new_price - current_price) / current_price * 100, 2)
    else:
        recent_high = float(np.max(high[-lookback:]))
        new_price = round(recent_high + atr * 1.5, 2)
        if new_price > current_price:
            invalidation.price = new_price
            invalidation.reason = f"追踪止损 (近{lookback}日高点 + 1.5ATR)"
            invalidation.status = "trailing"
            invalidation.rule = "trailing_stop"
            invalidation.distance_pct = round((new_price - current_price) / current_price * 100, 2)


def _handle_breakout_pre_gate(
    output: WorkflowOutput, df: pd.DataFrame, trend, env, tr, current_price: float,
    ts_code: str, lookback_days: int, enable_llm: bool, use_cache: bool,
) -> WorkflowOutput | None:
    """Handle decisive breakouts before the normal regime-specific flow."""
    if not tr.found:
        return None

    adx = env.adx_14 if env else 0
    has_directional_move = adx > 22 and trend.direction in ("uptrend", "downtrend")
    price_below_support = current_price < tr.support * 0.97
    price_above_resistance = current_price > tr.resistance * 1.03

    if price_below_support and trend.direction == "downtrend" and has_directional_move:
        events = identify_events(df, tr)
        output.trading_range = tr
        output.events = events
        ca = _build_confidence_axes(events, trend, tr, df, False, current_price)
        output.phase = _make_phase_result(
            Phase.MARKDOWN.value, MarketEnvironment.TRENDING.value,
            "markdown", _compute_raw_confidence(ca) + 0.2, ConfidenceLevel.MEDIUM.value, ca,
        )
        output.status = "markdown"
        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache, trailing_direction=-1)

    if price_above_resistance and trend.direction == "uptrend" and has_directional_move:
        events = identify_events(df, tr)
        output.trading_range = tr
        output.events = events
        ca = _build_confidence_axes(events, trend, tr, df, False, current_price)
        output.phase = _make_phase_result(
            Phase.MARKUP.value, MarketEnvironment.TRENDING.value,
            "markup", _compute_raw_confidence(ca) + 0.2, ConfidenceLevel.MEDIUM.value, ca,
        )
        output.status = "markup"
        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache, trailing_direction=1)

    return None


def _handle_trending_regime(
    output: WorkflowOutput, df: pd.DataFrame, trend, env, tr, current_price: float,
    ts_code: str, lookback_days: int, enable_llm: bool, use_cache: bool,
) -> WorkflowOutput | None:
    """Classify active-trend and trend-consolidation paths."""
    if env.environment != MarketEnvironment.TRENDING.value:
        return None

    adx = env.adx_14 if env else 0
    is_strong_trend = trend.strength == "strong" or adx > 25

    if tr.found:
        events = identify_events(df, tr)
        output.trading_range = tr
        output.events = events
        is_acc_path = trend.direction == "downtrend" or tr.preceding_trend == "downtrend"
        ca = _build_confidence_axes(events, trend, tr, df, is_acc_path, current_price)

        price_above_r = current_price > tr.resistance * 1.005
        price_below_s = current_price < tr.support * 0.995
        is_bullish = trend.direction == "uptrend" or ca.directional_bias > 0.2
        is_bearish = trend.direction == "downtrend" or ca.directional_bias < -0.2

        if is_strong_trend and is_bullish and price_above_r:
            output.phase = _make_phase_result(
                Phase.MARKUP.value, env.environment, "markup",
                min(ca.structure_clarity + 0.3, 1.0), ConfidenceLevel.MEDIUM.value, ca,
            )
            output.status = "markup"
        elif is_strong_trend and is_bearish and price_below_s:
            output.phase = _make_phase_result(
                Phase.MARKDOWN.value, env.environment, "markdown",
                min(ca.structure_clarity + 0.3, 1.0), ConfidenceLevel.MEDIUM.value, ca,
            )
            output.status = "markdown"
        else:
            stype = {"downtrend": "trend_decline", "uptrend": "trend_pullback"}.get(
                trend.direction, "trend_consolidation",
            )
            output.phase = _make_phase_result(
                Phase.TREND_CONTINUATION_CONSOLIDATION.value, env.environment,
                stype, ca.wyckoff_validity, ConfidenceLevel.UNLIKELY.value, ca,
            )
            output.status = "trend_continuation"

        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache)

    ca = _build_confidence_axes([], trend, tr, df, False, current_price)
    is_bullish = trend.direction == "uptrend" or ca.directional_bias > 0.2

    if is_strong_trend and is_bullish:
        output.phase = _make_phase_result(
            Phase.MARKUP.value, env.environment, "markup",
            min(ca.structure_clarity + 0.2, 1.0), ConfidenceLevel.MEDIUM.value, ca,
        )
        output.status = "markup"
    else:
        stype = {"uptrend": "trend_active", "downtrend": "trend_decline"}.get(
            trend.direction, "trend_consolidation",
        )
        output.phase = _make_phase_result(
            Phase.TREND_CONTINUATION_CONSOLIDATION.value, env.environment,
            stype, ca.wyckoff_validity, ConfidenceLevel.UNLIKELY.value, ca,
        )
        output.status = "trend_active"

    return _post_process(output, df, tr, [], ts_code, lookback_days, enable_llm, use_cache)


def _handle_range_regime(
    output: WorkflowOutput, df: pd.DataFrame, trend, env, tr, current_price: float,
    ts_code: str, lookback_days: int, enable_llm: bool, use_cache: bool,
) -> WorkflowOutput:
    """Handle non-trending TR and no-structure paths."""
    if not tr.found:
        output.status = "no_structure"
        return output

    output.trading_range = tr
    events = identify_events(df, tr)
    output.events = events

    if tr.environment_quality == "noise":
        ca = _build_confidence_axes(events, trend, tr, df, False, current_price)
        output.phase = _make_phase_result(
            Phase.NON_WYCKOFF_RANGE.value, env.environment,
            "non_wyckoff_range", ca.wyckoff_validity, ConfidenceLevel.UNLIKELY.value, ca,
        )
        output.status = "no_wyckoff_structure"
        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache)

    phase = determine_phase(trend, tr, events, df, env)
    output.phase = phase

    # L1 features are populated before phase gates so gated outputs remain inspectable.
    _run_l1_features(output, df, tr, events)

    if phase.current in (Phase.TREND_CONTINUATION_CONSOLIDATION.value, Phase.NON_WYCKOFF_RANGE.value):
        output.status = "non_wyckoff"
        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache)

    if phase.current == Phase.AMBIGUOUS.value:
        output.status = "ambiguous"
        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache)

    if phase.is_failed:
        output.status = "failed"
        output.alternative_interpretation = phase.alternative
        return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache)

    output.status = "complete"
    output.alternative_interpretation = phase.alternative
    return _post_process(output, df, tr, events, ts_code, lookback_days, enable_llm, use_cache)


# ─── Main Pipeline ──────────────────────────────────────────────────

def run_workflow(ts_code: str, lookback_days: int = 365, use_cache: bool = True, enable_llm: bool = False) -> WorkflowOutput:
    """执行完整的 Wyckoff 分析流水线.

    Pipeline:
    Step 1:  Trend → TrendResult
    Step 1b: Environment → MarketEnvironmentResult
    Step 2:  TR → TRResult (quality gate)
    Step 3:  Events → list[WyckoffEvent]
    Step 4:  Phase → PhaseResult (Wyckoff prerequisite gate)
    Step 5:  Cause → CauseResult
    Step 6:  Effect → EffectResult
    Step 7:  Invalidation → InvalidationResult
    Step 8:  L2 Context → L3 Context Doc → L4 LLM (optional)
    """
    # ─── Cache check ────────────────────────────────────────────────
    if use_cache:
        cached = get_cached(ts_code, lookback_days=lookback_days, enable_llm=enable_llm)
        if cached is not None:
            skip_cache = False
            if enable_llm:
                if not cached.llm_reasoning:
                    skip_cache = True
                elif cached.llm_reasoning.raw_response and cached.llm_reasoning.raw_response.startswith("llm_"):
                    skip_cache = True
                elif not cached.llm_reasoning.primary_scenario:
                    skip_cache = True
            if not skip_cache:
                cached._from_cache = True
                return cached

    output = WorkflowOutput(
        ts_code=ts_code,
        analysis_date=datetime.now().strftime("%Y-%m-%d"),
    )

    # ─── Data fetching ──────────────────────────────────────────────
    try:
        md = MarketData(ts_code, lookback_days=lookback_days)
    except Exception as e:
        output.status = f"data_error: {e}"
        return output

    if not md.has_data or md.trading_days < 60:
        output.status = "insufficient_data"
        return output

    df = md.daily
    output._daily = md.daily
    output._weekly = md.weekly

    # Step 0: Weekly Context
    output.weekly_context = analyze_weekly(md.weekly)

    # Step 1: Trend
    trend = identify_trend(df)
    output.trend = trend

    # Step 1b: Environment Gate
    env = classify_environment(df, trend)
    output.market_environment = env

    if env.environment == MarketEnvironment.VOLATILE_NOISY.value:
        output.status = "volatile_environment"
        return output

    # Step 2: Trading Range
    tr = detect_trading_range(df, trend)
    current_price = float(df["close"].iloc[-1])

    pre_gate = _handle_breakout_pre_gate(
        output, df, trend, env, tr, current_price, ts_code, lookback_days, enable_llm, use_cache,
    )
    if pre_gate is not None:
        return pre_gate

    trending = _handle_trending_regime(
        output, df, trend, env, tr, current_price, ts_code, lookback_days, enable_llm, use_cache,
    )
    if trending is not None:
        return trending

    return _handle_range_regime(
        output, df, trend, env, tr, current_price, ts_code, lookback_days, enable_llm, use_cache,
    )
