"""Data types for Wyckoff analysis engine."""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class TrendDirection(str, Enum):
    UPTREND = "uptrend"
    DOWNTREND = "downtrend"
    NEUTRAL = "neutral"


class TrendStrength(str, Enum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"


class Phase(str, Enum):
    INIT = "INIT"
    TR = "TR"
    ACCUMULATION = "ACCUMULATION"
    MARKUP = "MARKUP"
    DISTRIBUTION = "DISTRIBUTION"
    MARKDOWN = "MARKDOWN"
    AMBIGUOUS = "AMBIGUOUS"
    FAILED_ACCUMULATION = "FAILED_ACCUMULATION"
    FAILED_REDISTRIBUTION = "FAILED_REDISTRIBUTION"
    TREND_CONTINUATION_CONSOLIDATION = "TREND_CONTINUATION_CONSOLIDATION"
    NON_WYCKOFF_RANGE = "NON_WYCKOFF_RANGE"


class MarketEnvironment(str, Enum):
    TRENDING = "trending"
    TRADING_RANGE = "trading_range"
    VOLATILE_NOISY = "volatile_noisy"


class MarketStructure(str, Enum):
    TRUE_ACCUMULATION = "true_accumulation"
    RE_ACCUMULATION = "re_accumulation"
    DISTRIBUTION = "distribution"
    RE_DISTRIBUTION = "re_distribution"
    TREND_PULLBACK = "trend_pullback"
    TREND_DECLINE = "trend_decline"
    TREND_CONSOLIDATION = "trend_consolidation"
    TREND_CONTINUATION_CONSOLIDATION = "trend_continuation_consolidation"
    NON_WYCKOFF_RANGE = "non_wyckoff_range"
    FAILED_ACCUMULATION = "failed_accumulation"
    FAILED_REDISTRIBUTION = "failed_redistribution"


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNLIKELY = "UNLIKELY"
    AMBIGUOUS = "AMBIGUOUS"


class EventType(str, Enum):
    PS = "PS"
    SC = "SC"
    AR = "AR"
    ST = "ST"
    SPRING = "SPRING"
    SOS = "SOS"
    LPS = "LPS"
    BC = "BC"
    UT = "UT"
    UTAD = "UTAD"
    SOW = "SOW"
    LPSY = "LPSY"
    SHAKEOUT = "SHAKEOUT"


class WyckoffPhase(str, Enum):
    """Sub-phases within a Wyckoff structure (A→E)."""
    PHASE_A = "A"  # Stopping action — PS, SC, AR
    PHASE_B = "B"  # Building cause — ST tests, volume declining
    PHASE_C = "C"  # Spring / Upthrust — the critical test
    PHASE_D = "D"  # Trend emergence — SOS/SOW with volume
    PHASE_E = "E"  # Markup / Markdown — decisive move out


@dataclass
class TrendResult:
    direction: str = TrendDirection.NEUTRAL.value
    sma60_slope: float = 0.0
    price_vs_sma: str = "neutral"
    duration_days: int = 0
    strength: str = TrendStrength.WEAK.value
    ema20_slope: float = 0.0
    ema60_slope: float = 0.0
    swing_structure: str = ""  # "HH-HL", "LH-LL", "mixed"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MarketEnvironmentResult:
    environment: str = MarketEnvironment.VOLATILE_NOISY.value
    adx_14: float = 0.0
    atr_ratio: float = 0.0
    price_oscillation: float = 0.0
    trend_consistency: float = 0.0
    reasoning: str = ""
    regime_detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ConfidenceAxes:
    structure_clarity: float = 0.0
    directional_bias: float = 0.0
    wyckoff_validity: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WPhaseBoundary:
    phase: str = ""
    start_date: str = ""
    end_date: str = ""
    triggering_event: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TRResult:
    start: str = ""
    end: str = ""
    support: float = 0.0
    resistance: float = 0.0
    height: float = 0.0
    duration_days: int = 0
    preceding_trend: str = TrendDirection.NEUTRAL.value
    found: bool = False
    environment_quality: str = ""
    range_width_pct: float = 0.0
    range_position: float = 0.0  # 0=bottom, 1=top
    volatility_contraction: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class WyckoffEvent:
    type: str = ""
    date: str = ""
    price: float = 0.0
    volume_spike: bool = False
    candidate_confidence: float = 1.0  # 1.0 = confirmed (backward compat)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["volume_spike"] = bool(self.volume_spike)
        return d


@dataclass
class Evidence:
    type: str = ""
    score: float = 0.0
    date: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CounterEvidence:
    alternative: str = ""
    score: float = 0.0
    items: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "alternative": self.alternative,
            "score": self.score,
            "items": [asdict(i) if hasattr(i, "__dataclass_fields__") else i for i in self.items],
        }


@dataclass
class Interpretation:
    """Alternative interpretation when counter-evidence is significant."""
    phase: str = ""
    confidence: float = 0.0
    confidence_level: str = ""
    evidence: list = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "evidence": [asdict(e) if hasattr(e, "__dataclass_fields__") else e for e in self.evidence],
            "reasoning": self.reasoning,
        }


@dataclass
class PhaseResult:
    current: str = Phase.INIT.value
    confidence: float = 0.0
    confidence_level: str = ConfidenceLevel.UNLIKELY.value
    evidence: list = field(default_factory=list)
    counter_evidence: Optional[CounterEvidence] = None
    score_delta: float = 0.0
    missing_evidence: list = field(default_factory=list)
    previous_phase: str = ""
    transition_event: str = ""
    is_failed: bool = False
    alternative: Optional[Interpretation] = None
    wyckoff_phase: str = ""
    market_environment: str = ""
    structure_type: str = ""
    confidence_axes: Optional[ConfidenceAxes] = None
    phase_boundaries: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)  # list[ConflictItem]

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    def to_dict(self) -> dict:
        d = {
            "current": self.current,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "evidence": [e.to_dict() for e in self.evidence],
            "score_delta": self.score_delta,
            "missing_evidence": self.missing_evidence,
            "previous_phase": self.previous_phase,
            "transition_event": self.transition_event,
            "is_failed": self.is_failed,
            "wyckoff_phase": self.wyckoff_phase,
            "market_environment": self.market_environment,
            "structure_type": self.structure_type,
        }
        if self.counter_evidence:
            d["counter_evidence"] = self.counter_evidence.to_dict()
        if self.alternative:
            d["alternative"] = self.alternative.to_dict()
        if self.confidence_axes:
            d["confidence_axes"] = self.confidence_axes.to_dict()
        if self.phase_boundaries:
            d["phase_boundaries"] = [b.to_dict() for b in self.phase_boundaries]
        if self.conflicts:
            d["conflicts"] = [asdict(c) for c in self.conflicts]
        return d


@dataclass
class CauseResult:
    range_width_pct: float = 0.0
    duration_days: int = 0
    duration_factor: float = 1.0
    volume_quality: float = 0.0
    target_strength: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EffectResult:
    breakout_price: float = 0.0
    range_height: float = 0.0
    simple_target: float = 0.0
    conservative: float = 0.0
    moderate: float = 0.0
    aggressive: float = 0.0
    current_price: float = 0.0
    progress_pct: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InvalidationResult:
    price: float = 0.0
    reason: str = ""
    rule: str = ""
    distance_pct: float = 0.0
    status: str = "active"
    days_in_tr: int = 0
    decay_threshold: int = 180
    remaining: int = 0
    triggered: bool = False
    triggered_phase: str = ""

    def to_dict(self) -> dict:
        return {
            "price": self.price,
            "reason": self.reason,
            "rule": self.rule,
            "distance_pct": self.distance_pct,
            "status": self.status,
            "triggered": self.triggered,
            "triggered_phase": self.triggered_phase,
            "time_decay": {
                "days_in_tr": self.days_in_tr,
                "decay_threshold": self.decay_threshold,
                "remaining": self.remaining,
            },
        }


@dataclass
class EventCandidate:
    """Probabilistic event alongside the existing binary WyckoffEvent."""
    type: str = ""              # e.g. "possible_SC"
    confidence: float = 0.0     # 0.0-1.0 probability
    date: str = ""
    price: float = 0.0
    volume_spike: bool = False
    reasoning: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VolumeFeatures:
    """Volume feature category — L1 extraction."""
    climactic_volume_dates: list = field(default_factory=list)
    volume_trend: str = ""           # "declining", "stable", "rising"
    breakout_volume_expansion: float = 0.0
    effort_vs_result: float = 0.0    # volume effort / price result ratio
    avg_volume_ratio_tr: float = 0.0 # TR period avg vol / overall avg vol

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StructureFeatures:
    """Swing structure and compression features — L1 extraction."""
    swing_highs: list = field(default_factory=list)   # [(date, price), ...]
    swing_lows: list = field(default_factory=list)
    higher_highs: bool = False
    higher_lows: bool = False
    lower_highs: bool = False
    lower_lows: bool = False
    compression_detected: bool = False
    compression_ratio: float = 0.0
    support_respect_count: int = 0
    resistance_rejection_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FollowThroughFeatures:
    """Post-breakout behavior features — L1 extraction."""
    post_breakout_followthrough: float = 0.0  # % move after breakout
    failed_breakout: bool = False
    support_reclaim: bool = False
    continuation_strength: float = 0.0        # directional persistence
    bars_since_breakout: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ConflictItem:
    """Contradiction between evidence signals."""
    description: str = ""
    severity: str = ""    # "low", "medium", "high"
    evidence_for: str = ""
    evidence_against: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WeeklyContext:
    """Weekly timeframe context — higher-TF filter for daily analysis."""
    phase: str = ""       # "Accumulation", "Markup", "Distribution", "Markdown", "Range"
    trend: str = ""       # "Neutral Bullish", "Strong Bullish", "Bearish", etc.
    risk: str = ""        # "Low", "Medium", "High"
    adx: float = 0.0
    support: float = 0.0
    resistance: float = 0.0
    trend_direction: str = ""
    trend_strength: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ContextDocument:
    """L3 output — structured market context for LLM consumption."""
    summary: str = ""
    market_environment: dict = field(default_factory=dict)
    structure_assessment: dict = field(default_factory=dict)
    key_events: list = field(default_factory=list)
    confidence_breakdown: dict = field(default_factory=dict)
    contradictions: list = field(default_factory=list)
    scenarios: list = field(default_factory=list)  # [{label, probability, ...}]
    raw_features: dict = field(default_factory=dict)
    weekly_context: Optional[WeeklyContext] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.weekly_context:
            d["weekly_context"] = self.weekly_context.to_dict()
        return d


@dataclass
class LLMReasoningResult:
    """L4 output — probabilistic multi-scenario reasoning from LLM."""
    primary_scenario: str = ""
    primary_confidence: float = 0.0
    scenarios: list = field(default_factory=list)
    reasoning_chain: list = field(default_factory=list)
    key_risks: list = field(default_factory=list)
    suggested_action: str = ""
    raw_response: str = ""
    prompt: str = ""  # full prompt sent to LLM (system + user)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WorkflowOutput:
    ts_code: str = ""
    analysis_date: str = ""
    trend: Optional[TrendResult] = None
    trading_range: Optional[TRResult] = None
    events: list = field(default_factory=list)
    phase: Optional[PhaseResult] = None
    cause: Optional[CauseResult] = None
    effect: Optional[EffectResult] = None
    invalidation: Optional[InvalidationResult] = None
    status: str = "complete"
    alternative_interpretation: Optional[Interpretation] = None
    market_environment: Optional[MarketEnvironmentResult] = None
    volume_features: Optional["VolumeFeatures"] = None
    structure_features: Optional["StructureFeatures"] = None
    follow_through_features: Optional["FollowThroughFeatures"] = None
    event_candidates: list = field(default_factory=list)  # list[EventCandidate]
    context_document: Optional["ContextDocument"] = None
    llm_reasoning: Optional["LLMReasoningResult"] = None
    weekly_context: Optional["WeeklyContext"] = None
    # Raw DataFrames — excluded from serialization, used to avoid duplicate fetching
    _daily: object = field(default=None, repr=False, compare=False, init=False)
    _weekly: object = field(default=None, repr=False, compare=False, init=False)
    _from_cache: bool = field(default=False, repr=False, compare=False, init=False)

    def to_dict(self) -> dict:
        d = {
            "ts_code": self.ts_code,
            "analysis_date": self.analysis_date,
            "status": self.status,
        }
        if self.trend:
            d["trend"] = self.trend.to_dict()
        if self.trading_range:
            d["trading_range"] = self.trading_range.to_dict()
        if self.events:
            d["events"] = [e.to_dict() for e in self.events]
        if self.phase:
            d["phase"] = self.phase.to_dict()
        if self.cause:
            d["cause"] = self.cause.to_dict()
        if self.effect:
            d["effect"] = self.effect.to_dict()
        if self.invalidation:
            d["invalidation"] = self.invalidation.to_dict()
        if self.alternative_interpretation:
            d["alternative_interpretation"] = self.alternative_interpretation.to_dict()
        if self.market_environment:
            d["market_environment"] = self.market_environment.to_dict()
        if self.volume_features:
            d["volume_features"] = asdict(self.volume_features)
        if self.structure_features:
            d["structure_features"] = asdict(self.structure_features)
        if self.follow_through_features:
            d["follow_through_features"] = asdict(self.follow_through_features)
        if self.event_candidates:
            d["event_candidates"] = [asdict(e) for e in self.event_candidates]
        if self.context_document:
            d["context_document"] = asdict(self.context_document)
        if self.llm_reasoning:
            d["llm_reasoning"] = asdict(self.llm_reasoning)
        if self.weekly_context:
            d["weekly_context"] = self.weekly_context.to_dict()
        return d
