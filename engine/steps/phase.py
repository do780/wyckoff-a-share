"""Step 4: Determine Current Phase — Strict Wyckoff Methodology.

Market environment gate → TR quality gate → Wyckoff prerequisite validation →
Structure differentiation → Three-axis confidence → Event-driven phase boundaries.

Accumulation requires: SC + AR + at least one of (ST, Spring, Shakeout)
Distribution requires: BC + at least one of (UT, UTAD, SOW)
Without prerequisites → TREND_CONTINUATION_CONSOLIDATION (not AMBIGUOUS)
"""

import numpy as np
import pandas as pd

from engine.types import (
    TrendResult, TRResult, WyckoffEvent, PhaseResult,
    Evidence, CounterEvidence, Interpretation, Phase, ConfidenceLevel,
    WyckoffPhase, MarketEnvironment, MarketStructure,
    ConfidenceAxes, WPhaseBoundary, TrendDirection, ConflictItem,
)


# ─── Evidence Scoring Tables ─────────────────────────────────────

ACCUMULATION_EVIDENCE = {
    "PS appears": 0.05,
    "SC volume spike": 0.15,
    "Spring recovery": 0.15,
    "Spring volume shrink": 0.10,
    "Shakeout recovery": 0.10,
    "Decreasing supply": 0.10,
    "AR after SC": 0.05,
    "ST higher low": 0.10,
    "SOS volume confirm": 0.10,
    "Midpoint reclaimed": 0.10,
    "LPS holds breakout": 0.10,
    "Breakout confirmed": 0.15,
}

DISTRIBUTION_EVIDENCE = {
    "BC volume spike": 0.15,
    "UT reversal": 0.10,
    "UTAD reversal": 0.15,
    "UTAD volume expand": 0.10,
    "Decreasing demand": 0.10,
    "SOW volume confirm": 0.10,
    "LPSY holds supply": 0.10,
    "Breakdown confirmed": 0.15,
}


def _confidence_level(score: float) -> str:
    if score >= 0.80:
        return ConfidenceLevel.HIGH.value
    elif score >= 0.50:
        return ConfidenceLevel.MEDIUM.value
    elif score >= 0.30:
        return ConfidenceLevel.LOW.value
    else:
        return ConfidenceLevel.UNLIKELY.value


# ─── Wyckoff Prerequisite Validation ────────────────────────────

def _validate_wyckoff_prerequisites(
    events: list[WyckoffEvent],
    is_accumulation_path: bool,
) -> tuple[bool, str]:
    """Check if event sequence meets minimum Wyckoff criteria.

    Returns (is_valid, reason).
    """
    types = [e.type for e in events]

    if is_accumulation_path:
        has_sc = "SC" in types
        has_ar = "AR" in types
        has_test = "ST" in types or "SPRING" in types or "SHAKEOUT" in types

        if not has_sc:
            return False, "missing_sc"
        if not has_ar:
            return False, "missing_ar"
        if not has_test:
            return False, "missing_test"
        return True, ""
    else:
        has_bc = "BC" in types
        has_action = "UT" in types or "UTAD" in types or "SOW" in types

        if not has_bc:
            return False, "missing_bc"
        if not has_action:
            return False, "missing_ut_sow"
        return True, ""


# ─── BC Validation ───────────────────────────────────────────────

def _validate_bc(bc_event: WyckoffEvent, df: pd.DataFrame) -> bool:
    """BC is invalid if price makes 3+ higher highs above BC level."""
    if df.empty:
        return True

    bc_date = pd.to_datetime(bc_event.date)
    post_bc = df[df["trade_date"] > bc_date]
    if post_bc.empty:
        return True

    higher_highs = post_bc[post_bc["high"] > bc_event.price]
    return len(higher_highs) < 3


# ─── Structure Differentiation ───────────────────────────────────

def _classify_structure_type(
    trend: TrendResult,
    tr: TRResult,
    is_accumulation_path: bool,
    wyckoff_valid: bool,
    tr_quality: str,
) -> str:
    """Classify the market structure subtype."""
    if not wyckoff_valid:
        if tr_quality == "noise":
            return MarketStructure.NON_WYCKOFF_RANGE.value
        return MarketStructure.TREND_PULLBACK.value

    preceding = tr.preceding_trend

    if is_accumulation_path:
        if preceding == TrendDirection.DOWNTREND.value:
            return MarketStructure.TRUE_ACCUMULATION.value
        else:
            return MarketStructure.RE_ACCUMULATION.value
    else:
        if preceding == TrendDirection.UPTREND.value:
            return MarketStructure.DISTRIBUTION.value
        else:
            return MarketStructure.RE_DISTRIBUTION.value


# ─── Three-Axis Confidence ──────────────────────────────────────

def _compute_structure_clarity(
    events: list[WyckoffEvent],
    tr: TRResult,
    df: pd.DataFrame,
    evidence: list[Evidence],
) -> float:
    """How readable and structurally coherent is the chart (0-1).

    Measures readability — NOT Wyckoff completeness.
    A clean trend consolidation with clear S/R should score 0.60-0.80
    even if no Wyckoff events are present.
    """
    score = 0.0

    # 1. Trend detectability (0.25): is there a clear directional move?
    if not df.empty and len(df) >= 60:
        first_close = float(df["close"].iloc[0])
        last_close = float(df["close"].iloc[-1])
        if first_close > 0:
            pct_change = abs(last_close - first_close) / first_close
            score += min(pct_change / 0.10, 1.0) * 0.25  # 10% move = full score

    # 2. Range definition (0.25): are S/R levels clear?
    if tr.found and not df.empty:
        tr_data = df[(df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)]
        if len(tr_data) >= 10:
            support_touches = int((tr_data["low"] <= tr.support * 1.01).sum())
            resistance_touches = int((tr_data["high"] >= tr.resistance * 0.99).sum())
            touch_score = min((support_touches + resistance_touches) / 4, 1.0)
            score += touch_score * 0.25

    # 3. Swing consistency (0.25): do bars close predominantly in trend direction?
    if not df.empty and len(df) >= 30:
        closes = df["close"].values
        net_direction = closes[-1] - closes[0]
        if abs(net_direction) > 0:
            aligned = sum(
                1 for i in range(1, len(closes))
                if (closes[i] - closes[i - 1]) * net_direction > 0
            )
            consistency = aligned / max(len(closes) - 1, 1)
            score += min(consistency * 1.5, 1.0) * 0.25

    # 4. Volatility coherence (0.25): is volume pattern consistent?
    if not df.empty and "vol" in df.columns and len(df) >= 20:
        vol = df["vol"].astype(float)
        mean_vol = vol.mean()
        if mean_vol > 0:
            vol_cv = vol.std() / mean_vol  # coefficient of variation
            coherence = max(1.0 - vol_cv / 2.5, 0.0)
            score += coherence * 0.25

    # Floor: any valid dataset with 60+ bars has some readable structure
    if not df.empty and len(df) >= 60:
        score = max(score, 0.25)

    return min(score, 1.0)


def _compute_directional_bias(
    trend: TrendResult,
    tr: TRResult,
    events: list[WyckoffEvent],
    current_price: float,
) -> float:
    """Directional lean from -1 (bearish) to +1 (bullish)."""
    bias = 0.0
    types = [e.type for e in events]

    # Preceding trend influence
    if trend.direction == TrendDirection.UPTREND.value:
        bias += 0.3 if trend.strength == "strong" else 0.15
    elif trend.direction == TrendDirection.DOWNTREND.value:
        bias -= 0.3 if trend.strength == "strong" else 0.15

    # Price position in TR
    if tr.found and tr.height > 0:
        position = (current_price - tr.support) / tr.height
        bias += (position - 0.5) * 0.4  # -0.2 to +0.2

    # SOS/LPS vs SOW/LPSY
    if "SOS" in types:
        bias += 0.2
    if "LPS" in types:
        bias += 0.1
    if "SOW" in types:
        bias -= 0.2
    if "LPSY" in types:
        bias -= 0.1

    return max(min(bias, 1.0), -1.0)


def _compute_wyckoff_validity(
    events: list[WyckoffEvent],
    is_accumulation_path: bool,
    tr: TRResult,
) -> float:
    """How well does this match Wyckoff methodology (0-1)."""
    score = 0.0
    types = [e.type for e in events]

    if is_accumulation_path:
        # Prerequisites (0.4)
        if "SC" in types:
            score += 0.15
        if "AR" in types:
            score += 0.1
        if "ST" in types or "SPRING" in types or "SHAKEOUT" in types:
            score += 0.15

        # Event sequencing (0.3)
        if "SC" in types and "AR" in types:
            sc_idx = types.index("SC")
            ar_idx = types.index("AR")
            if ar_idx > sc_idx:
                score += 0.1

        if "SPRING" in types or "SHAKEOUT" in types:
            spring_type = "SPRING" if "SPRING" in types else "SHAKEOUT"
            if spring_type in types:
                spring_idx = types.index(spring_type)
                if "SC" in types and spring_idx > types.index("SC"):
                    score += 0.1

        if "SOS" in types:
            score += 0.1

        # Confirmation (0.3)
        if "SOS" in types:
            sos = next(e for e in events if e.type == "SOS")
            if sos.volume_spike:
                score += 0.15
        if "LPS" in types:
            score += 0.1
        if any(e.type == "Breakout confirmed" for e in []):  # placeholder
            score += 0.05

    else:
        # Distribution prerequisites (0.4)
        if "BC" in types:
            score += 0.15
        if "UT" in types or "UTAD" in types:
            score += 0.15
        if "SOW" in types:
            score += 0.1

        # Sequencing (0.3)
        if "BC" in types:
            bc_idx = types.index("BC")
            if "UTAD" in types and types.index("UTAD") > bc_idx:
                score += 0.15
            elif "UT" in types and types.index("UT") > bc_idx:
                score += 0.1
            if "SOW" in types and types.index("SOW") > bc_idx:
                score += 0.1

        # Confirmation (0.3)
        if "SOW" in types:
            sow = next(e for e in events if e.type == "SOW")
            if sow.volume_spike:
                score += 0.15
        if "LPSY" in types:
            score += 0.1
        if any(e.type == "Breakdown confirmed" for e in []):
            score += 0.05

    return min(score, 1.0)


# ─── Event-Driven Phase Boundaries ──────────────────────────────

def _determine_event_driven_phases(
    events: list[WyckoffEvent],
    tr: TRResult,
    is_accumulation: bool,
) -> list[WPhaseBoundary]:
    """Map Wyckoff phases to actual event date ranges."""
    boundaries = []
    types = [e.type for e in events]

    if is_accumulation:
        # Phase A: TR start → AR
        ar_date = _event_date(events, "AR") or tr.end
        boundaries.append(WPhaseBoundary(
            phase=WyckoffPhase.PHASE_A.value,
            start_date=tr.start,
            end_date=ar_date,
            triggering_event="AR",
        ))

        # Phase B: AR → Spring/Shakeout
        spring_date = _event_date(events, "SPRING") or _event_date(events, "SHAKEOUT")
        if spring_date:
            boundaries.append(WPhaseBoundary(
                phase=WyckoffPhase.PHASE_B.value,
                start_date=ar_date,
                end_date=spring_date,
                triggering_event="SPRING" if "SPRING" in types else "SHAKEOUT",
            ))

            # Phase C: Spring/Shakeout date
            boundaries.append(WPhaseBoundary(
                phase=WyckoffPhase.PHASE_C.value,
                start_date=spring_date,
                end_date=spring_date,
                triggering_event="SPRING" if "SPRING" in types else "SHAKEOUT",
            ))

            # Phase D: Spring → SOS
            sos_date = _event_date(events, "SOS")
            if sos_date:
                boundaries.append(WPhaseBoundary(
                    phase=WyckoffPhase.PHASE_D.value,
                    start_date=spring_date,
                    end_date=sos_date,
                    triggering_event="SOS",
                ))

                # Phase E: SOS → end
                boundaries.append(WPhaseBoundary(
                    phase=WyckoffPhase.PHASE_E.value,
                    start_date=sos_date,
                    end_date=tr.end,
                    triggering_event="SOS",
                ))
            else:
                # Phase D without SOS confirmed
                boundaries.append(WPhaseBoundary(
                    phase=WyckoffPhase.PHASE_D.value,
                    start_date=spring_date,
                    end_date=tr.end,
                    triggering_event="",
                ))
        else:
            # No spring — Phase B extends to end
            boundaries.append(WPhaseBoundary(
                phase=WyckoffPhase.PHASE_B.value,
                start_date=ar_date,
                end_date=tr.end,
                triggering_event="",
            ))

    else:
        # Distribution: A → BC, B → UT/UTAD, C → UT/UTAD, D → SOW, E → end
        bc_date = _event_date(events, "BC") or tr.end
        boundaries.append(WPhaseBoundary(
            phase=WyckoffPhase.PHASE_A.value,
            start_date=tr.start,
            end_date=bc_date,
            triggering_event="BC",
        ))

        utad_date = _event_date(events, "UTAD") or _event_date(events, "UT")
        if utad_date:
            boundaries.append(WPhaseBoundary(
                phase=WyckoffPhase.PHASE_B.value,
                start_date=bc_date,
                end_date=utad_date,
                triggering_event="UTAD" if "UTAD" in types else "UT",
            ))

            boundaries.append(WPhaseBoundary(
                phase=WyckoffPhase.PHASE_C.value,
                start_date=utad_date,
                end_date=utad_date,
                triggering_event="UTAD" if "UTAD" in types else "UT",
            ))

            sow_date = _event_date(events, "SOW")
            if sow_date:
                boundaries.append(WPhaseBoundary(
                    phase=WyckoffPhase.PHASE_D.value,
                    start_date=utad_date,
                    end_date=sow_date,
                    triggering_event="SOW",
                ))

                boundaries.append(WPhaseBoundary(
                    phase=WyckoffPhase.PHASE_E.value,
                    start_date=sow_date,
                    end_date=tr.end,
                    triggering_event="SOW",
                ))
            else:
                boundaries.append(WPhaseBoundary(
                    phase=WyckoffPhase.PHASE_D.value,
                    start_date=utad_date,
                    end_date=tr.end,
                    triggering_event="",
                ))
        else:
            boundaries.append(WPhaseBoundary(
                phase=WyckoffPhase.PHASE_B.value,
                start_date=bc_date,
                end_date=tr.end,
                triggering_event="",
            ))

    return boundaries


def _event_date(events: list[WyckoffEvent], event_type: str) -> str | None:
    """Get date of first event of given type."""
    for e in events:
        if e.type == event_type:
            return e.date
    return None


# ─── Failure Detection ───────────────────────────────────────────

_FAILED_EVIDENCE = {
    Phase.MARKUP.value: ("Breakout confirmed", "LPS holds breakout"),
    Phase.MARKDOWN.value: ("Breakdown confirmed", "LPSY holds supply"),
    Phase.ACCUMULATION.value: ("Breakout confirmed", "LPS holds breakout"),
    Phase.DISTRIBUTION.value: ("Breakdown confirmed", "LPSY holds supply"),
}


def _detect_failure(
    current_phase: str,
    current_price: float,
    tr,
    evidence: list,
    event_types: list,
) -> tuple[str, list, str]:
    """Check if a transitioned or committed phase has failed."""
    is_failed = False
    transition_event = ""

    if current_phase == Phase.MARKUP.value and current_price < tr.resistance:
        is_failed = True
        transition_event = "price_below_resistance"
    elif current_phase == Phase.MARKDOWN.value and current_price > tr.support:
        is_failed = True
        transition_event = "price_above_support"
    elif current_phase == Phase.ACCUMULATION.value and current_price < tr.support:
        is_failed = True
        transition_event = "support_broken"
    elif current_phase == Phase.DISTRIBUTION.value and current_price > tr.resistance:
        is_failed = True
        transition_event = "resistance_broken"

    if not is_failed:
        return current_phase, evidence, ""

    remove_types = _FAILED_EVIDENCE.get(current_phase, ())
    filtered = [e for e in evidence if e.type not in remove_types]

    if current_phase in (Phase.ACCUMULATION.value, Phase.MARKUP.value):
        failed_phase = Phase.FAILED_ACCUMULATION.value
    else:
        failed_phase = Phase.FAILED_REDISTRIBUTION.value

    return failed_phase, filtered, transition_event


# ─── Confidence Penalties ────────────────────────────────────────

def _apply_confidence_penalties(
    primary_score: float,
    df: pd.DataFrame,
    tr,
    current_price: float,
    is_acc: bool,
    events: list[WyckoffEvent],
) -> float:
    """Apply confidence penalties for structural weakness."""
    penalty = 0.0
    event_types = [e.type for e in events]

    if df.empty or not tr.found:
        return primary_score

    tr_df = df[(df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)]

    # Penalty: support breaks after Spring
    if is_acc and "SPRING" in event_types:
        spr = next(e for e in events if e.type == "SPRING")
        post_spring = tr_df[tr_df["trade_date"] > spr.date]
        if not post_spring.empty and (post_spring["close"] < tr.support).any():
            penalty += 0.15

    # Penalty: resistance breaks after UTAD
    if not is_acc and "UTAD" in event_types:
        utad = next(e for e in events if e.type == "UTAD")
        post_utad = tr_df[tr_df["trade_date"] > utad.date]
        if not post_utad.empty and (post_utad["close"] > tr.resistance).any():
            penalty += 0.15

    # Penalty: volume expands on selloff in second half of TR
    if len(tr_df) >= 20:
        second_half = tr_df.iloc[len(tr_df) // 2:]
        down_bars = second_half[second_half["close"] < second_half["open"]]
        up_bars = second_half[second_half["close"] >= second_half["open"]]
        if not down_bars.empty and not up_bars.empty:
            if down_bars["vol"].mean() > up_bars["vol"].mean() * 1.2:
                penalty += 0.10

    # Penalty: price cannot reclaim midpoint
    midpoint = tr.support + tr.height * 0.5
    if current_price < midpoint:
        penalty += 0.10

    return max(primary_score - penalty, 0.0)


# ─── Alternative Interpretation ──────────────────────────────────

def _build_alternative(
    primary_phase: str,
    counter_score: float,
    counter_evidence_items: list,
    is_accumulation_path: bool,
    score_delta: float,
) -> Interpretation | None:
    """Build an alternative interpretation when counter-evidence is significant."""
    if score_delta >= 0.40 or counter_score <= 0.20:
        return None

    alt_phase = Phase.DISTRIBUTION.value if is_accumulation_path else Phase.ACCUMULATION.value
    conf_level = _confidence_level(counter_score)

    reasoning = (
        f"反面证据 score={counter_score:.2f}, "
        f"与主要判断 delta={score_delta:.2f}. "
        f"另一种解读: {alt_phase}"
    )

    return Interpretation(
        phase=alt_phase,
        confidence=round(counter_score, 2),
        confidence_level=conf_level,
        evidence=counter_evidence_items,
        reasoning=reasoning,
    )


# ─── Main Phase Determination ────────────────────────────────────

def determine_phase(
    trend: TrendResult,
    tr: TRResult,
    events: list[WyckoffEvent],
    df: pd.DataFrame,
    market_env=None,
) -> PhaseResult:
    """Strict Wyckoff phase determination with environment gate."""

    if not tr.found:
        return PhaseResult(current=Phase.INIT.value, confidence=0.0, confidence_level=ConfidenceLevel.UNLIKELY.value)

    event_types = [e.type for e in events]
    is_accumulation_path = trend.direction == "downtrend" or tr.preceding_trend == "downtrend"

    # ─── Wyckoff Prerequisite Validation ───────────────────────
    wyckoff_valid, prereq_reason = _validate_wyckoff_prerequisites(events, is_accumulation_path)

    if not wyckoff_valid:
        # Not a Wyckoff structure — classify as non-Wyckoff
        tr_quality = tr.environment_quality or "marginal"
        if tr_quality == "noise":
            structure_type = MarketStructure.NON_WYCKOFF_RANGE.value
            phase = Phase.NON_WYCKOFF_RANGE.value
        else:
            # Direction-aware structure naming
            if trend.direction == "downtrend":
                structure_type = MarketStructure.TREND_DECLINE.value
            elif trend.direction == "uptrend":
                structure_type = MarketStructure.TREND_PULLBACK.value
            else:
                structure_type = MarketStructure.TREND_CONSOLIDATION.value
            phase = Phase.TREND_CONTINUATION_CONSOLIDATION.value

        # Still compute three-axis confidence for context
        current_price = float(df["close"].iloc[-1]) if not df.empty else 0.0
        structure_clarity = _compute_structure_clarity(events, tr, df, [])
        directional_bias = _compute_directional_bias(trend, tr, events, current_price)
        wyckoff_validity_score = _compute_wyckoff_validity(events, is_accumulation_path, tr)

        env_str = market_env.environment if market_env else ""
        return PhaseResult(
            current=phase,
            confidence=round(wyckoff_validity_score, 2),
            confidence_level=ConfidenceLevel.UNLIKELY.value,
            market_environment=env_str,
            structure_type=structure_type,
            confidence_axes=ConfidenceAxes(
                structure_clarity=round(structure_clarity, 2),
                directional_bias=round(directional_bias, 2),
                wyckoff_validity=round(wyckoff_validity_score, 2),
            ),
        )

    # ─── Validate BC if distribution path ──────────────────────
    if not is_accumulation_path and "BC" in event_types:
        bc = next(e for e in events if e.type == "BC")
        if not _validate_bc(bc, df):
            current_price = float(df["close"].iloc[-1]) if not df.empty else 0.0
            structure_clarity = _compute_structure_clarity(events, tr, df, [])
            directional_bias = _compute_directional_bias(trend, tr, events, current_price)
            wyckoff_validity_score = _compute_wyckoff_validity(events, is_accumulation_path, tr)
            env_str = market_env.environment if market_env else ""
            return PhaseResult(
                current=Phase.NON_WYCKOFF_RANGE.value,
                confidence=0.0,
                confidence_level=ConfidenceLevel.UNLIKELY.value,
                market_environment=env_str,
                structure_type=MarketStructure.NON_WYCKOFF_RANGE.value,
                confidence_axes=ConfidenceAxes(
                    structure_clarity=round(structure_clarity, 2),
                    directional_bias=round(directional_bias, 2),
                    wyckoff_validity=round(wyckoff_validity_score, 2),
                ),
            )

    # ─── Score Accumulation Evidence ───────────────────────────
    acc_evidence = []
    acc_score = 0.0

    if "PS" in event_types:
        ps = next(e for e in events if e.type == "PS")
        acc_evidence.append(Evidence("PS appears", 0.05, ps.date))
        acc_score += 0.05

    if "SC" in event_types:
        sc = next(e for e in events if e.type == "SC")
        if sc.volume_spike:
            acc_evidence.append(Evidence("SC volume spike", 0.15, sc.date))
            acc_score += 0.15

    if "SPRING" in event_types:
        spr = next(e for e in events if e.type == "SPRING")
        acc_evidence.append(Evidence("Spring recovery", 0.15, spr.date))
        acc_score += 0.15
        if not spr.volume_spike:
            acc_evidence.append(Evidence("Spring volume shrink", 0.10, spr.date))
            acc_score += 0.10

    if "SHAKEOUT" in event_types:
        sho = next(e for e in events if e.type == "SHAKEOUT")
        acc_evidence.append(Evidence("Shakeout recovery", 0.10, sho.date))
        acc_score += 0.10

    if "AR" in event_types and "SC" in event_types:
        ar = next(e for e in events if e.type == "AR")
        acc_evidence.append(Evidence("AR after SC", 0.05, ar.date))
        acc_score += 0.05

    if "ST" in event_types and "SC" in event_types:
        st = next(e for e in events if e.type == "ST")
        sc = next(e for e in events if e.type == "SC")
        if st.price > sc.price:
            acc_evidence.append(Evidence("ST higher low", 0.10, st.date))
            acc_score += 0.10

    if "SOS" in event_types:
        sos = next(e for e in events if e.type == "SOS")
        if sos.volume_spike:
            acc_evidence.append(Evidence("SOS volume confirm", 0.10, sos.date))
            acc_score += 0.10

    if not df.empty:
        current_price = float(df["close"].iloc[-1])
        midpoint = tr.support + tr.height * 0.5
        if current_price > midpoint:
            acc_evidence.append(Evidence("Midpoint reclaimed", 0.10, df["trade_date"].iloc[-1].strftime("%Y-%m-%d")))
            acc_score += 0.10

    if "LPS" in event_types:
        lps = next(e for e in events if e.type == "LPS")
        acc_evidence.append(Evidence("LPS holds breakout", 0.10, lps.date))
        acc_score += 0.10

    if tr.found and len(df) > 40:
        tr_df = df[(df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)]
        if len(tr_df) >= 20:
            first_half = tr_df.iloc[:len(tr_df) // 2]["vol"].mean()
            second_half = tr_df.iloc[len(tr_df) // 2:]["vol"].mean()
            if second_half < first_half * 0.85:
                acc_evidence.append(Evidence("Decreasing supply", 0.10, tr.end))
                acc_score += 0.10

    if "SOS" in event_types:
        post_tr = df[df["trade_date"] > tr.end]
        if len(post_tr) >= 3:
            confirmed = (post_tr.head(3)["close"] > tr.resistance).all()
            if confirmed:
                acc_evidence.append(Evidence("Breakout confirmed", 0.15, post_tr.iloc[2]["trade_date"].strftime("%Y-%m-%d")))
                acc_score += 0.15

    # ─── Score Distribution Evidence ───────────────────────────
    dist_evidence = []
    dist_score = 0.0

    if "BC" in event_types:
        bc = next(e for e in events if e.type == "BC")
        if bc.volume_spike:
            dist_evidence.append(Evidence("BC volume spike", 0.15, bc.date))
            dist_score += 0.15

    if "UT" in event_types:
        ut = next(e for e in events if e.type == "UT")
        dist_evidence.append(Evidence("UT reversal", 0.10, ut.date))
        dist_score += 0.10

    if "UTAD" in event_types:
        utad = next(e for e in events if e.type == "UTAD")
        dist_evidence.append(Evidence("UTAD reversal", 0.15, utad.date))
        dist_score += 0.15
        if utad.volume_spike:
            dist_evidence.append(Evidence("UTAD volume expand", 0.10, utad.date))
            dist_score += 0.10

    if "SOW" in event_types:
        sow = next(e for e in events if e.type == "SOW")
        if sow.volume_spike:
            dist_evidence.append(Evidence("SOW volume confirm", 0.10, sow.date))
            dist_score += 0.10

    if "LPSY" in event_types:
        lpsy = next(e for e in events if e.type == "LPSY")
        dist_evidence.append(Evidence("LPSY holds supply", 0.10, lpsy.date))
        dist_score += 0.10

    if tr.found and len(df) > 40:
        tr_df = df[(df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)]
        if len(tr_df) >= 20:
            first_half = tr_df.iloc[:len(tr_df) // 2]["vol"].mean()
            second_half = tr_df.iloc[len(tr_df) // 2:]["vol"].mean()
            if second_half < first_half * 0.85:
                dist_evidence.append(Evidence("Decreasing demand", 0.10, tr.end))
                dist_score += 0.10

    if "SOW" in event_types:
        post_tr = df[df["trade_date"] > tr.end]
        if len(post_tr) >= 3:
            confirmed = (post_tr.head(3)["close"] < tr.support).all()
            if confirmed:
                dist_evidence.append(Evidence("Breakdown confirmed", 0.15, post_tr.iloc[2]["trade_date"].strftime("%Y-%m-%d")))
                dist_score += 0.15

    # ─── Select Primary Path ───────────────────────────────────
    if is_accumulation_path:
        primary_score = acc_score
        counter_score = dist_score
        counter = CounterEvidence(alternative="DISTRIBUTION", score=counter_score, items=dist_evidence)
        missing = [k for k in ACCUMULATION_EVIDENCE if k not in [e.type for e in acc_evidence]]
    else:
        primary_score = dist_score
        counter_score = acc_score
        counter = CounterEvidence(alternative="ACCUMULATION", score=counter_score, items=acc_evidence)
        missing = [k for k in DISTRIBUTION_EVIDENCE if k not in [e.type for e in dist_evidence]]

    score_delta = primary_score - counter_score

    # ─── AMBIGUOUS Gate ────────────────────────────────────────
    if score_delta < 0.15:
        env_str = market_env.environment if market_env else ""
        return PhaseResult(
            current=Phase.AMBIGUOUS.value,
            confidence=score_delta,
            confidence_level=ConfidenceLevel.AMBIGUOUS.value,
            evidence=acc_evidence if is_accumulation_path else dist_evidence,
            counter_evidence=counter,
            score_delta=score_delta,
            missing_evidence=missing,
            market_environment=env_str,
        )

    # ─── Classification Check (relaxed: any 1 key event suffices) ─
    if is_accumulation_path:
        has_spring = "SPRING" in event_types or "SHAKEOUT" in event_types
        has_sos = "SOS" in event_types
        has_sc = "SC" in event_types

        if not (has_spring or has_sos or has_sc):
            env_str = market_env.environment if market_env else ""
            return PhaseResult(
                current=Phase.AMBIGUOUS.value,
                confidence=score_delta,
                confidence_level=ConfidenceLevel.LOW.value,
                evidence=acc_evidence,
                counter_evidence=counter,
                score_delta=score_delta,
                missing_evidence=missing,
                market_environment=env_str,
            )

        current_phase = Phase.ACCUMULATION.value
        if "SOS" in event_types and "Breakout confirmed" in [e.type for e in acc_evidence]:
            current_phase = Phase.MARKUP.value
        evidence = acc_evidence
    else:
        has_bc = "BC" in event_types
        has_ut = "UTAD" in event_types or "UT" in event_types
        has_sow = "SOW" in event_types

        if not (has_bc or has_ut or has_sow):
            env_str = market_env.environment if market_env else ""
            return PhaseResult(
                current=Phase.AMBIGUOUS.value,
                confidence=score_delta,
                confidence_level=ConfidenceLevel.LOW.value,
                evidence=dist_evidence,
                counter_evidence=counter,
                score_delta=score_delta,
                missing_evidence=missing,
                market_environment=env_str,
            )

        current_phase = Phase.DISTRIBUTION.value
        if "SOW" in event_types and "Breakdown confirmed" in [e.type for e in dist_evidence]:
            current_phase = Phase.MARKDOWN.value
        evidence = dist_evidence

    # ─── Event-Driven Phase Boundaries ─────────────────────────
    phase_boundaries = _determine_event_driven_phases(events, tr, is_accumulation_path)

    # Sub-phase label: determined by last boundary
    wyckoff_phase = phase_boundaries[-1].phase if phase_boundaries else ""

    # ─── Failure Detection ─────────────────────────────────────
    previous_phase = ""
    transition_event = ""
    is_failed = False

    if not df.empty:
        current_price = float(df["close"].iloc[-1])
        failed_phase, filtered_evidence, transition_event = _detect_failure(
            current_phase, current_price, tr, evidence, event_types,
        )
        if transition_event:
            previous_phase = current_phase
            current_phase = failed_phase
            evidence = filtered_evidence
            is_failed = True
            primary_score = sum(e.score for e in evidence)
            score_delta = primary_score - counter_score

    if is_failed and score_delta < 0.15:
        env_str = market_env.environment if market_env else ""
        return PhaseResult(
            current=Phase.AMBIGUOUS.value,
            confidence=score_delta,
            confidence_level=ConfidenceLevel.AMBIGUOUS.value,
            evidence=evidence,
            counter_evidence=counter,
            score_delta=round(score_delta, 2),
            missing_evidence=missing,
            previous_phase=previous_phase,
            transition_event=transition_event,
            is_failed=True,
            market_environment=env_str,
        )

    # ─── Confidence Penalties ──────────────────────────────────
    if not df.empty:
        current_price = float(df["close"].iloc[-1])
        primary_score = _apply_confidence_penalties(
            primary_score, df, tr, current_price, is_accumulation_path, events,
        )

    # ─── Three-Axis Confidence ─────────────────────────────────
    if not df.empty:
        current_price = float(df["close"].iloc[-1])
    else:
        current_price = 0.0

    structure_clarity = _compute_structure_clarity(events, tr, df, evidence)
    directional_bias = _compute_directional_bias(trend, tr, events, current_price)
    wyckoff_validity_score = _compute_wyckoff_validity(events, is_accumulation_path, tr)

    confidence_axes = ConfidenceAxes(
        structure_clarity=round(structure_clarity, 2),
        directional_bias=round(directional_bias, 2),
        wyckoff_validity=round(wyckoff_validity_score, 2),
    )

    # ─── Structure Differentiation ─────────────────────────────
    tr_quality = tr.environment_quality or "marginal"
    structure_type = _classify_structure_type(
        trend, tr, is_accumulation_path, True, tr_quality,
    )
    if current_phase == Phase.FAILED_ACCUMULATION.value:
        structure_type = MarketStructure.FAILED_ACCUMULATION.value
    elif current_phase == Phase.FAILED_REDISTRIBUTION.value:
        structure_type = MarketStructure.FAILED_REDISTRIBUTION.value

    # ─── Alternative Interpretation ────────────────────────────
    alternative = _build_alternative(
        current_phase, counter_score, counter.items,
        is_accumulation_path, score_delta,
    )

    # ─── Final Confidence ──────────────────────────────────────
    confidence = min((structure_clarity + wyckoff_validity_score) / 2, 1.0)
    conf_level = _confidence_level(confidence)
    if score_delta < 0.30:
        if conf_level == ConfidenceLevel.HIGH.value:
            conf_level = ConfidenceLevel.MEDIUM.value
        elif conf_level == ConfidenceLevel.MEDIUM.value:
            conf_level = ConfidenceLevel.LOW.value

    env_str = market_env.environment if market_env else ""

    # ─── Conflict Detection ──────────────────────────────────────
    conflicts = _detect_conflicts(events, tr, df, is_accumulation_path)

    return PhaseResult(
        current=current_phase,
        confidence=round(confidence, 2),
        confidence_level=conf_level,
        evidence=evidence,
        counter_evidence=counter,
        score_delta=round(score_delta, 2),
        missing_evidence=missing,
        previous_phase=previous_phase,
        transition_event=transition_event,
        is_failed=is_failed,
        alternative=alternative,
        wyckoff_phase=wyckoff_phase,
        market_environment=env_str,
        structure_type=structure_type,
        confidence_axes=confidence_axes,
        phase_boundaries=phase_boundaries,
        conflicts=conflicts,
    )


def _detect_conflicts(
    events: list[WyckoffEvent], tr: TRResult,
    df: pd.DataFrame, is_accumulation_path: bool,
) -> list[ConflictItem]:
    """Detect contradictions between evidence signals."""
    conflicts = []
    if not tr.found or df.empty:
        return conflicts

    event_types = [e.type for e in events]
    tr_mask = (df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)
    tr_df = df[tr_mask]
    if tr_df.empty:
        return conflicts

    avg_vol = tr_df["vol"].mean()

    # Conflict 1: Spring with climactic volume (should be shrunk supply)
    if "SPRING" in event_types:
        spr = next(e for e in events if e.type == "SPRING")
        if spr.volume_spike:
            conflicts.append(ConflictItem(
                description="Spring detected but volume was climactic (not shrunk)",
                severity="high",
                evidence_for="Price broke support and recovered",
                evidence_against="Volume expanded — indicates supply, not absorption",
            ))

    # Conflict 2: SOS without volume expansion
    if "SOS" in event_types:
        sos = next(e for e in events if e.type == "SOS")
        if not sos.volume_spike:
            conflicts.append(ConflictItem(
                description="SOS without volume expansion",
                severity="medium",
                evidence_for="Price broke above resistance",
                evidence_against="No volume confirmation — weak buying pressure",
            ))

    # Conflict 3: Volume increasing in 2nd half of TR (contradicts accumulation)
    if len(tr_df) >= 20:
        half = len(tr_df) // 2
        first_half_vol = tr_df.iloc[:half]["vol"].mean()
        second_half_vol = tr_df.iloc[half:]["vol"].mean()
        if is_accumulation_path and second_half_vol > first_half_vol * 1.1:
            conflicts.append(ConflictItem(
                description="Volume increasing in second half of TR",
                severity="medium",
                evidence_for="Accumulation pattern detected",
                evidence_against="Rising volume suggests continued distribution, not absorption",
            ))

    # Conflict 4: Price at resistance but distribution evidence is weak
    if not df.empty:
        current_price = float(df["close"].iloc[-1])
        if current_price > tr.resistance * 0.98 and is_accumulation_path:
            dist_events = [e for e in events if e.type in ("BC", "UT", "UTAD", "SOW")]
            if len(dist_events) >= 2:
                conflicts.append(ConflictItem(
                    description="Price at resistance with significant distribution signals",
                    severity="high",
                    evidence_for="Accumulation path selected",
                    evidence_against=f"Found {len(dist_events)} distribution events: {[e.type for e in dist_events]}",
                ))

    return conflicts
