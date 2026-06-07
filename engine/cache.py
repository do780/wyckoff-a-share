"""结果缓存层 — 避免重复调用 API.

策略: 同一股票同一天的分析结果缓存到 JSON 文件, 次日自动失效.
"""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from engine.types import WorkflowOutput


class _NumpyEncoder(json.JSONEncoder):
    """Handle numpy types that standard json.dumps can't serialize."""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


CACHE_DIR = Path(__file__).parent.parent / ".cache"
CACHE_SCHEMA_VERSION = "v2"


def _cache_key(
    ts_code: str,
    lookback_days: int | None = None,
    enable_llm: bool = False,
) -> str:
    today = datetime.now().strftime("%Y%m%d")
    safe_code = ts_code.replace(".", "_")
    lookback_part = f"lb{lookback_days}" if lookback_days is not None else "lbdefault"
    llm_part = "llm" if enable_llm else "base"
    return f"{safe_code}_{today}_{lookback_part}_{llm_part}_{CACHE_SCHEMA_VERSION}"


def _cache_path(
    ts_code: str,
    lookback_days: int | None = None,
    enable_llm: bool = False,
) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR / f"{_cache_key(ts_code, lookback_days, enable_llm)}.json"


def get_cached(
    ts_code: str,
    lookback_days: int | None = None,
    enable_llm: bool = False,
) -> WorkflowOutput | None:
    """读取今日缓存, 无则返回 None."""
    path = _cache_path(ts_code, lookback_days, enable_llm)
    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return _dict_to_output(data)
    except (json.JSONDecodeError, KeyError, TypeError, OSError):
        return None


def save_cache(
    ts_code: str,
    output: WorkflowOutput,
    lookback_days: int | None = None,
    enable_llm: bool = False,
) -> None:
    """保存分析结果到缓存文件."""
    path = _cache_path(ts_code, lookback_days, enable_llm)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_name = f.name
            json.dump(output.to_dict(), f, ensure_ascii=False, indent=2, cls=_NumpyEncoder)
            f.write("\n")
        os.replace(tmp_name, path)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def clear_old_cache() -> int:
    """清除过期缓存 (非今天的文件), 返回删除数量."""
    if not CACHE_DIR.exists():
        return 0

    today = datetime.now().strftime("%Y%m%d")
    removed = 0
    for p in CACHE_DIR.glob("*.json"):
        if today not in p.stem:
            p.unlink()
            removed += 1
    return removed


def _dict_to_output(data: dict) -> WorkflowOutput:
    """从 dict 重建 WorkflowOutput (简化版, 够用于 UI 展示)."""
    from engine.types import (
        TrendResult, TRResult, WyckoffEvent, PhaseResult,
        CauseResult, EffectResult, InvalidationResult,
        Evidence, CounterEvidence, Interpretation,
        MarketEnvironmentResult, ConfidenceAxes, WPhaseBoundary,
        VolumeFeatures, StructureFeatures, FollowThroughFeatures,
        EventCandidate, ConflictItem, ContextDocument, LLMReasoningResult,
        WeeklyContext,
    )

    output = WorkflowOutput(
        ts_code=data.get("ts_code", ""),
        analysis_date=data.get("analysis_date", ""),
        status=data.get("status", "complete"),
    )

    if "trend" in data:
        output.trend = TrendResult(**data["trend"])
    if "trading_range" in data:
        output.trading_range = TRResult(**data["trading_range"])
    if "events" in data:
        output.events = [WyckoffEvent(**e) for e in data["events"]]
    if "phase" in data:
        p = data["phase"]
        evidence = [Evidence(**e) for e in p.get("evidence", [])]
        counter = None
        if "counter_evidence" in p:
            ce = p["counter_evidence"]
            counter = CounterEvidence(
                alternative=ce["alternative"],
                score=ce["score"],
                items=[Evidence(**e) for e in ce.get("items", [])],
            )
        alternative = None
        if "alternative" in p:
            alt = p["alternative"]
            alternative = Interpretation(
                phase=alt.get("phase", ""),
                confidence=alt.get("confidence", 0),
                confidence_level=alt.get("confidence_level", ""),
                evidence=[Evidence(**e) for e in alt.get("evidence", [])],
                reasoning=alt.get("reasoning", ""),
            )
        conf_axes = None
        if "confidence_axes" in p:
            ca = p["confidence_axes"]
            conf_axes = ConfidenceAxes(
                structure_clarity=ca.get("structure_clarity", 0),
                directional_bias=ca.get("directional_bias", 0),
                wyckoff_validity=ca.get("wyckoff_validity", 0),
            )
        phase_boundaries = []
        if "phase_boundaries" in p:
            phase_boundaries = [WPhaseBoundary(**b) for b in p["phase_boundaries"]]
        conflicts = []
        if "conflicts" in p:
            conflicts = [ConflictItem(**c) for c in p["conflicts"]]
        output.phase = PhaseResult(
            current=p["current"],
            confidence=p["confidence"],
            confidence_level=p["confidence_level"],
            evidence=evidence,
            counter_evidence=counter,
            score_delta=p.get("score_delta", 0),
            missing_evidence=p.get("missing_evidence", []),
            previous_phase=p.get("previous_phase", ""),
            transition_event=p.get("transition_event", ""),
            is_failed=p.get("is_failed", False),
            alternative=alternative,
            wyckoff_phase=p.get("wyckoff_phase", ""),
            market_environment=p.get("market_environment", ""),
            structure_type=p.get("structure_type", ""),
            confidence_axes=conf_axes,
            phase_boundaries=phase_boundaries,
            conflicts=conflicts,
        )
    if "cause" in data:
        output.cause = CauseResult(**data["cause"])
    if "effect" in data:
        output.effect = EffectResult(**data["effect"])
    if "invalidation" in data:
        inv = data["invalidation"]
        td = inv.get("time_decay", {})
        output.invalidation = InvalidationResult(
            price=inv.get("price", 0),
            reason=inv.get("reason", ""),
            rule=inv.get("rule", ""),
            distance_pct=inv.get("distance_pct", 0),
            status=inv.get("status", "active"),
            days_in_tr=td.get("days_in_tr", 0),
            decay_threshold=td.get("decay_threshold", 180),
            remaining=td.get("remaining", 0),
            triggered=inv.get("triggered", False),
            triggered_phase=inv.get("triggered_phase", ""),
        )
    if "alternative_interpretation" in data:
        alt = data["alternative_interpretation"]
        output.alternative_interpretation = Interpretation(
            phase=alt.get("phase", ""),
            confidence=alt.get("confidence", 0),
            confidence_level=alt.get("confidence_level", ""),
            evidence=[Evidence(**e) for e in alt.get("evidence", [])],
            reasoning=alt.get("reasoning", ""),
        )
    if "market_environment" in data:
        me = data["market_environment"]
        output.market_environment = MarketEnvironmentResult(**me)
    if "volume_features" in data:
        output.volume_features = VolumeFeatures(**data["volume_features"])
    if "structure_features" in data:
        output.structure_features = StructureFeatures(**data["structure_features"])
    if "follow_through_features" in data:
        output.follow_through_features = FollowThroughFeatures(**data["follow_through_features"])
    if "event_candidates" in data:
        output.event_candidates = [EventCandidate(**e) for e in data["event_candidates"]]
    if "context_document" in data:
        output.context_document = ContextDocument(**data["context_document"])
    if "llm_reasoning" in data:
        output.llm_reasoning = LLMReasoningResult(**data["llm_reasoning"])
    if "weekly_context" in data and data["weekly_context"]:
        output.weekly_context = WeeklyContext(**data["weekly_context"])

    return output
