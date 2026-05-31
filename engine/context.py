"""L2: Structural Context Engine.

Synthesizes L1 features into semantic labels for context understanding.
Composition function — no new computation, re-organizes existing data.
"""

from engine.types import WorkflowOutput


def build_structural_context(output: WorkflowOutput) -> dict:
    """Build semantic context from L1 features.

    Returns dict with narrative labels for each feature dimension.
    """
    ctx = {
        "environment_assessment": _assess_environment(output),
        "trend_quality": _assess_trend(output),
        "range_quality": _assess_range(output),
        "volume_profile": _assess_volume(output),
        "swing_structure": _assess_structure(output),
        "event_completeness": _compute_event_completeness(output),
        "contradiction_level": _assess_contradictions(output),
        "phase_coherence": _compute_phase_coherence(output),
    }
    return ctx


def _assess_environment(output: WorkflowOutput) -> str:
    if not output.market_environment:
        return "unknown"
    env = output.market_environment.environment
    adx = output.market_environment.adx_14
    if env == "trading_range":
        if adx < 15:
            return "tight_range"
        return "normal_range"
    elif env == "trending":
        if adx > 40:
            return "strong_trend"
        return "moderate_trend"
    return "noisy"


def _assess_trend(output: WorkflowOutput) -> str:
    if not output.trend:
        return "unknown"
    t = output.trend
    if t.direction == "neutral" and t.strength == "weak":
        return "directionless"
    parts = []
    if t.swing_structure:
        parts.append(t.swing_structure)
    if t.strength:
        parts.append(t.strength)
    return "_".join(parts) if parts else t.direction


def _assess_range(output: WorkflowOutput) -> str:
    if not output.trading_range or not output.trading_range.found:
        return "no_range"
    tr = output.trading_range
    parts = []
    parts.append(tr.environment_quality or "marginal")
    if tr.volatility_contraction:
        parts.append("contracting")
    if tr.range_width_pct > 0:
        if tr.range_width_pct < 8:
            parts.append("tight")
        elif tr.range_width_pct > 20:
            parts.append("wide")
    return "_".join(parts)


def _assess_volume(output: WorkflowOutput) -> str:
    if not output.volume_features:
        return "unknown"
    vf = output.volume_features
    parts = []
    if vf.volume_trend:
        parts.append(vf.volume_trend)
    if vf.climactic_volume_dates:
        parts.append(f"climactic_x{len(vf.climactic_volume_dates)}")
    if vf.avg_volume_ratio_tr > 1.2:
        parts.append("elevated")
    elif vf.avg_volume_ratio_tr < 0.8:
        parts.append("suppressed")
    return "_".join(parts) if parts else "normal"


def _assess_structure(output: WorkflowOutput) -> str:
    if not output.structure_features:
        return "unknown"
    sf = output.structure_features
    parts = []
    if sf.higher_highs and sf.higher_lows:
        parts.append("bullish_structure")
    elif sf.lower_highs and sf.lower_lows:
        parts.append("bearish_structure")
    else:
        parts.append("mixed_structure")
    if sf.compression_detected:
        parts.append("compressing")
    return "_".join(parts)


def _compute_event_completeness(output: WorkflowOutput) -> float:
    """How many expected Wyckoff events were detected? 0.0-1.0."""
    if not output.phase or not output.events:
        return 0.0
    event_types = {e.type for e in output.events}
    if output.phase.current in ("ACCUMULATION", "MARKUP"):
        expected = {"SC", "AR", "SPRING", "SOS"}
        found = expected & event_types
        return len(found) / len(expected)
    elif output.phase.current in ("DISTRIBUTION", "MARKDOWN"):
        expected = {"BC", "UT", "SOW"}
        found = expected & event_types
        return len(found) / len(expected)
    return 0.0


def _assess_contradictions(output: WorkflowOutput) -> str:
    if not output.phase or not output.phase.conflicts:
        return "none"
    high = sum(1 for c in output.phase.conflicts if c.severity == "high")
    medium = sum(1 for c in output.phase.conflicts if c.severity == "medium")
    if high > 0:
        return f"high_{high}_conflicts"
    if medium > 0:
        return f"medium_{medium}_conflicts"
    return "low"


def _compute_phase_coherence(output: WorkflowOutput) -> float:
    """Do all signals agree? 0.0-1.0."""
    if not output.phase:
        return 0.0

    score = 0.5  # base

    # Confidence axes agreement
    if output.phase.confidence_axes:
        ca = output.phase.confidence_axes
        if ca.structure_clarity > 0.5 and ca.wyckoff_validity > 0.5:
            score += 0.2
        if abs(ca.directional_bias) > 0.5:
            score += 0.1

    # Conflicts penalty
    if output.phase.conflicts:
        high = sum(1 for c in output.phase.conflicts if c.severity == "high")
        score -= high * 0.15

    # Event completeness bonus
    completeness = _compute_event_completeness(output)
    score += completeness * 0.2

    return max(0.0, min(1.0, score))
