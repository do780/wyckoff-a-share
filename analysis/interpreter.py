"""Analysis Interpreter — 将引擎输出翻译为用户可读的结构认知.

规则引擎, 不依赖 LLM. 读取 WorkflowOutput, 输出:
- 市场环境
- 结构类型
- 当前阶段解读
- 主力行为解释
- 关键证据链
- 三轴置信度
- 风险与失效
- 推演结论
"""

from engine.types import (
    WorkflowOutput, Phase, ConfidenceLevel, WyckoffPhase,
    MarketEnvironment, MarketStructure, ContextDocument, WeeklyContext,
)


# ─── 市场环境解读 ────────────────────────────────────────────────

ENVIRONMENT_NARRATIVE = {
    MarketEnvironment.TRENDING.value: {
        "label": "趋势环境 Trending",
        "desc": "市场处于明确趋势中, 方向性波动主导",
        "icon": "📈",
    },
    MarketEnvironment.TRADING_RANGE.value: {
        "label": "震荡区间 Trading Range",
        "desc": "价格在区间内波动, 适合威科夫分析",
        "icon": "↔️",
    },
    MarketEnvironment.VOLATILE_NOISY.value: {
        "label": "波动噪声 Volatile/Noisy",
        "desc": "价格波动不可预测, 威科夫分析不可靠",
        "icon": "🌊",
    },
}


# ─── 结构类型解读 ────────────────────────────────────────────────

STRUCTURE_NARRATIVE = {
    MarketStructure.TRUE_ACCUMULATION.value: {
        "label": "真正吸筹 True Accumulation",
        "desc": "下跌后的威科夫吸筹 — 潜在反转",
        "icon": "📥",
    },
    MarketStructure.RE_ACCUMULATION.value: {
        "label": "再吸筹 Re-Accumulation",
        "desc": "上涨后的整理 — 趋势延续形态",
        "icon": "🔄",
    },
    MarketStructure.DISTRIBUTION.value: {
        "label": "派发 Distribution",
        "desc": "上涨后的威科夫派发 — 潜在反转",
        "icon": "📤",
    },
    MarketStructure.RE_DISTRIBUTION.value: {
        "label": "再派发 Re-Distribution",
        "desc": "下跌后的整理 — 趋势延续形态",
        "icon": "🔄",
    },
    MarketStructure.FAILED_ACCUMULATION.value: {
        "label": "吸筹失败 Failed Accumulation",
        "desc": "吸筹/突破条件失效 — 需要重新评估方向",
        "icon": "⚠️",
    },
    MarketStructure.FAILED_REDISTRIBUTION.value: {
        "label": "派发失败 Failed Redistribution",
        "desc": "派发/跌破条件失效 — 需要重新评估方向",
        "icon": "⚠️",
    },
    MarketStructure.TREND_PULLBACK.value: {
        "label": "趋势回撤 Trend Pullback",
        "desc": "趋势中的整理 — 非威科夫结构",
        "icon": "↩️",
    },
    MarketStructure.TREND_CONTINUATION_CONSOLIDATION.value: {
        "label": "趋势延续整理 Trend Continuation",
        "desc": "趋势中的暂停 — 非威科夫结构",
        "icon": "⏸️",
    },
    MarketStructure.NON_WYCKOFF_RANGE.value: {
        "label": "非威科夫区间 Non-Wyckoff Range",
        "desc": "价格横盘但不具备威科夫特征",
        "icon": "❓",
    },
}


# ─── 阶段 → 主力行为映射 ────────────────────────────────────────

PHASE_NARRATIVE = {
    Phase.ACCUMULATION.value: {
        "label": "吸筹 Accumulation",
        "action": "主力正在低位收集筹码",
        "icon": "📥",
        "phases": {
            "A": "止跌阶段 — SC 恐慌抛售后形成初始支撑",
            "B": "构建阶段 — 价格在区间内震荡, 主力反复洗盘吸筹",
            "C": "测试阶段 — Spring 假跌破确认支撑有效",
            "D": "确认阶段 — SOS 放量突破, 主力开始发力",
            "E": "启动阶段 — 突破确认, 进入 Markup",
        },
    },
    Phase.MARKUP.value: {
        "label": "拉升 Markup",
        "action": "主力正在推高价格",
        "icon": "📈",
        "phases": {
            "A": "初期上涨 — 突破后快速拉升",
            "B": "中期整理 — 短暂回调洗盘",
            "C": "加速阶段 — 趋势加速上行",
        },
    },
    Phase.DISTRIBUTION.value: {
        "label": "派发 Distribution",
        "action": "主力正在高位出货",
        "icon": "📤",
        "phases": {
            "A": "初始派发 — BC 买入高潮后形成顶部",
            "B": "构建阶段 — 价格在区间内震荡, 主力逐步出货",
            "C": "测试阶段 — UTAD 假突破诱多",
            "D": "确认阶段 — SOW 弱势信号出现",
            "E": "破位阶段 — 跌破支撑, 进入 Markdown",
        },
    },
    Phase.MARKDOWN.value: {
        "label": "下跌 Markdown",
        "action": "主力正在打压出货或离场",
        "icon": "📉",
        "phases": {
            "A": "初期下跌 — 破位后快速下行",
            "B": "中期反弹 — 短暂反弹诱多",
            "C": "加速下跌 — 趋势加速下行",
        },
    },
    Phase.AMBIGUOUS.value: {
        "label": "结构模糊 Ambiguous",
        "action": "多空力量均衡, 方向不明",
        "icon": "❓",
        "phases": {},
    },
    Phase.FAILED_ACCUMULATION.value: {
        "label": "吸筹失败 Failed Accumulation",
        "action": "突破失败, 价格回落至区间内",
        "icon": "⚠️",
        "phases": {
            "A": "SOS 突破后未能站稳, 价格回落至阻力位以下",
            "B": "可能是假突破, 需观察后续走势",
        },
    },
    Phase.FAILED_REDISTRIBUTION.value: {
        "label": "派发失败 Failed Redistribution",
        "action": "跌破失败, 价格反弹回区间内",
        "icon": "⚠️",
        "phases": {
            "A": "SOW 跌破后未能持续, 价格反弹至支撑位以上",
            "B": "可能是假跌破, 需观察后续走势",
        },
    },
    Phase.TREND_CONTINUATION_CONSOLIDATION.value: {
        "label": "趋势延续整理 Trend Continuation",
        "action": "价格在趋势中整理, 非威科夫结构",
        "icon": "⏸️",
        "phases": {},
    },
    Phase.NON_WYCKOFF_RANGE.value: {
        "label": "非威科夫区间 Non-Wyckoff Range",
        "action": "价格横盘但不具备威科夫特征",
        "icon": "❓",
        "phases": {},
    },
}

# ─── 事件 → 含义映射 ────────────────────────────────────────────

EVENT_MEANING = {
    "PS": {"cn": "初步支撑", "desc": "下跌趋势中首次出现买盘, 成交量放大, 可能接近底部"},
    "SC": {"cn": "抛售高潮", "desc": "恐慌性抛售, 成交量放大, 标志下跌可能见底"},
    "AR": {"cn": "自动反弹", "desc": "SC 后的自然反弹, 确定 TR 上边界"},
    "ST": {"cn": "二次测试", "desc": "回测 SC 低点, 若缩量则确认支撑"},
    "SPRING": {"cn": "弹簧/假跌破", "desc": "跌破支撑后快速收回, 清洗止损盘, 关键买入信号"},
    "SHAKEOUT": {"cn": "洗盘", "desc": "跌破支撑后立即收回, 快速清洗浮筹"},
    "SOS": {"cn": "强势信号", "desc": "放量突破阻力, 主力开始发力"},
    "LPS": {"cn": "最后支撑", "desc": "突破后回踩不破, 确认突破有效"},
    "BC": {"cn": "买入高潮", "desc": "放量冲高, 可能是顶部信号"},
    "UT": {"cn": "上冲回落", "desc": "突破阻力后回落, 派发信号"},
    "UTAD": {"cn": "假突破", "desc": "突破阻力后快速回落, 诱多陷阱"},
    "SOW": {"cn": "弱势信号", "desc": "跌破支撑, 确认派发结构"},
    "LPSY": {"cn": "最后供应", "desc": "反弹至供应位受阻, 确认下跌趋势"},
}

# ─── Wyckoff Sub-Phase Narratives ──────────────────────────────

WYCKOFF_PHASE_NARRATIVE = {
    WyckoffPhase.PHASE_A.value: {
        "label": "Phase A — 止跌",
        "desc": "PS → SC → AR: 下跌趋势停止, 初始支撑形成",
    },
    WyckoffPhase.PHASE_B.value: {
        "label": "Phase B — 构建 Cause",
        "desc": "ST 反复测试, 成交量递减, 区间收窄, 积蓄能量",
    },
    WyckoffPhase.PHASE_C.value: {
        "label": "Phase C — 关键测试",
        "desc": "Spring/UTAD: 最后的假动作, 清洗对手盘",
    },
    WyckoffPhase.PHASE_D.value: {
        "label": "Phase D — 趋势萌芽",
        "desc": "SOS/SOW 出现, Cause 转化为 Effect",
    },
    WyckoffPhase.PHASE_E.value: {
        "label": "Phase E — 趋势确认",
        "desc": "价格脱离区间, 趋势确立",
    },
}


def interpret(output: WorkflowOutput) -> dict:
    """将 WorkflowOutput 翻译为用户可读的结构分析.

    Returns dict with:
        market_environment, market_environment_desc, market_environment_icon,
        structure_type, structure_type_label, structure_type_desc, structure_type_icon,
        phase_label, phase_action, phase_icon,
        confidence, confidence_level, quality_score,
        confidence_axes: {structure_clarity, directional_bias, wyckoff_validity},
        evidence_narrative, missing_narrative, counter_narrative,
        event_meanings, risk_summary, target_zone, conclusion,
        raw_phase, is_failed, transition_event, previous_phase,
        alternative_narrative, wyckoff_phase, wyckoff_phase_label,
    """
    result = {
        "market_environment": "",
        "market_environment_desc": "",
        "market_environment_icon": "",
        "structure_type": "",
        "structure_type_label": "",
        "structure_type_desc": "",
        "structure_type_icon": "",
        "phase_label": "",
        "phase_action": "",
        "phase_icon": "",
        "confidence": 0.0,
        "confidence_level": "",
        "quality_score": 0,
        "confidence_axes": {
            "structure_clarity": 0.0,
            "directional_bias": 0.0,
            "wyckoff_validity": 0.0,
        },
        "evidence_narrative": [],
        "missing_narrative": [],
        "counter_narrative": "",
        "event_meanings": [],
        "risk_summary": "",
        "target_zone": "",
        "conclusion": "",
        "raw_phase": "",
        "is_failed": False,
        "transition_event": "",
        "previous_phase": "",
        "alternative_narrative": None,
        "wyckoff_phase": "",
        "wyckoff_phase_label": "",
        "weekly_context": {},
    }

    # ─── Market Environment ────────────────────────────────────
    if output.market_environment:
        env_info = ENVIRONMENT_NARRATIVE.get(output.market_environment.environment, {})
        result["market_environment"] = output.market_environment.environment
        result["market_environment_desc"] = env_info.get("desc", "")
        result["market_environment_icon"] = env_info.get("icon", "")

    # Override env desc if structure is non-Wyckoff
    _non_wyckoff_types = (
        MarketStructure.TREND_CONTINUATION_CONSOLIDATION.value,
        MarketStructure.NON_WYCKOFF_RANGE.value,
        MarketStructure.TREND_PULLBACK.value,
    )
    if output.phase and output.phase.structure_type in _non_wyckoff_types:
        trend_dir = ""
        if output.trend:
            if output.trend.direction == "uptrend":
                trend_dir = "偏多"
            elif output.trend.direction == "downtrend":
                trend_dir = "偏空"
        # Soften wording based on ADX — low ADX means weak trend, not strong markdown
        adx = output.market_environment.adx_14 if output.market_environment else 0
        if trend_dir:
            if adx < 25:
                result["market_environment_desc"] = (
                    f"{trend_dir}背景下的弱势整理结构"
                )
            else:
                result["market_environment_desc"] = (
                    f"{trend_dir}背景下的趋势整理, 威科夫结构特征较弱"
                )
        else:
            result["market_environment_desc"] = (
                "当前市场以趋势延续逻辑为主, 威科夫结构特征较弱"
            )

    # Hierarchical regime narrative
    if output.market_environment and output.market_environment.regime_detail:
        regime = output.market_environment.regime_detail
        broad = regime.get("broad_direction", "neutral")
        local = regime.get("local_behavior", "mixed")
        intermediate_regime = regime.get("intermediate_regime", "transitional")

        broad_cn = {"bullish": "偏多", "bearish": "偏空", "neutral": "中性"}.get(broad, "中性")
        local_cn = {"pullback": "短期回撤", "bounce": "短期反弹", "aligned": "方向一致", "mixed": "方向分歧"}.get(local, "")
        regime_cn = {"consolidation": "整理", "trending": "趋势", "transitional": "过渡"}.get(intermediate_regime, "")

        result["regime_narrative"] = f"中期{regime_cn}, 大方向{broad_cn}, {local_cn}"
        result["regime_detail"] = regime

    # ─── Weekly Context ────────────────────────────────
    if output.weekly_context:
        wc = output.weekly_context
        result["weekly_context"] = wc.to_dict()

    # ─── Structure Type ────────────────────────────────────────
    phase = output.phase
    if phase and phase.structure_type:
        struct_info = STRUCTURE_NARRATIVE.get(phase.structure_type, {})
        result["structure_type"] = phase.structure_type
        result["structure_type_label"] = struct_info.get("label", phase.structure_type)
        result["structure_type_desc"] = struct_info.get("desc", "")
        result["structure_type_icon"] = struct_info.get("icon", "")

    if not phase:
        result["phase_label"] = "无结构"
        result["conclusion"] = "未检测到有效的威科夫结构。"
        return result

    # 阶段信息
    info = PHASE_NARRATIVE.get(phase.current, PHASE_NARRATIVE[Phase.AMBIGUOUS.value])
    result["phase_label"] = info["label"]
    result["phase_action"] = info["action"]
    result["phase_icon"] = info["icon"]
    result["raw_phase"] = phase.current

    # Low-confidence guard: suppress directional action
    if phase.confidence <= 0.2 or phase.confidence_level in (
        ConfidenceLevel.AMBIGUOUS.value, ConfidenceLevel.UNLIKELY.value,
    ):
        result["phase_action"] = "结构不明, 置信度不足, 建议观望"

    # 失效信息
    result["is_failed"] = phase.is_failed
    result["transition_event"] = phase.transition_event
    result["previous_phase"] = phase.previous_phase

    # Wyckoff Sub-Phase
    if phase.wyckoff_phase:
        result["wyckoff_phase"] = phase.wyckoff_phase
        wp_info = WYCKOFF_PHASE_NARRATIVE.get(phase.wyckoff_phase, {})
        result["wyckoff_phase_label"] = wp_info.get("label", "")
        result["phase_label"] += f"  |  {wp_info.get('label', '')}"

    # 备选解读
    alt = output.alternative_interpretation
    if alt and alt.phase:
        alt_info = PHASE_NARRATIVE.get(alt.phase, {})
        result["alternative_narrative"] = {
            "label": alt_info.get("label", alt.phase),
            "action": alt_info.get("action", ""),
            "confidence": alt.confidence,
            "confidence_level": alt.confidence_level,
            "reasoning": alt.reasoning,
        }

    # 置信度
    result["confidence"] = phase.confidence
    result["confidence_level"] = phase.confidence_level
    result["quality_score"] = int(phase.confidence * 100)

    # Three-axis confidence
    if phase.confidence_axes:
        result["confidence_axes"] = phase.confidence_axes.to_dict()

    # 证据链
    for ev in phase.evidence:
        meaning = _evidence_text(ev.type)
        result["evidence_narrative"].append(f"{meaning} ({ev.date})")

    # 缺失证据
    for me in phase.missing_evidence:
        result["missing_narrative"].append(f"{me} 未出现")

    # 反证
    if phase.counter_evidence and phase.counter_evidence.score > 0:
        ce = phase.counter_evidence
        result["counter_narrative"] = (
            f"反面证据: {ce.alternative} ({ce.score:.2f})"
        )

    # 事件含义
    for event in output.events:
        em = EVENT_MEANING.get(event.type, {})
        result["event_meanings"].append({
            "type": event.type,
            "cn": em.get("cn", event.type),
            "desc": em.get("desc", ""),
            "date": event.date,
            "price": event.price,
            "volume_spike": event.volume_spike,
        })

    # 风险
    risk_parts = []
    inv = output.invalidation
    if inv and inv.status == "active" and inv.price > 0:
        risk_parts.append(f"失效位 {inv.price} ({inv.reason}), 距离当前 {inv.distance_pct:+.1f}%")
    elif inv and inv.status == "expired":
        risk_parts.append(f"原失效位已过期 ({inv.reason})")

    wc = output.weekly_context
    if wc and wc.risk:
        risk_parts.append(f"周线风险: {wc.risk} (ADX={wc.adx}, {wc.trend})")

    if risk_parts:
        result["risk_summary"] = "; ".join(risk_parts)
    else:
        result["risk_summary"] = "无显著风险"

    # 目标
    eff = output.effect
    if eff and eff.moderate > 0:
        result["target_zone"] = (
            f"目标区域 {eff.conservative:.0f} ~ {eff.aggressive:.0f} "
            f"(进度 {eff.progress_pct:.0f}%)"
        )
    else:
        result["target_zone"] = "无目标投影"

    # 推演结论
    result["conclusion"] = _build_conclusion(output, info, phase.confidence_level)

    # Final synthesis: reconcile bias with scenario
    result = _synthesize_context(result, output)

    return result


def _evidence_text(evidence_type: str) -> str:
    """证据类型 → 可读文本."""
    mapping = {
        "PS appears": "PS 初步支撑出现",
        "SC volume spike": "SC 放量确认",
        "Spring recovery": "Spring 假跌破成功",
        "Spring volume shrink": "Spring 缩量 (健康信号)",
        "Shakeout recovery": "洗盘后快速恢复",
        "Decreasing supply": "TR 后半段卖压衰减",
        "AR after SC": "SC 后自动反弹确认",
        "ST higher low": "ST 形成更高低点",
        "SOS volume confirm": "SOS 放量突破确认",
        "Midpoint reclaimed": "价格回到 TR 中点以上",
        "LPS holds breakout": "LPS 回踩支撑有效",
        "Breakout confirmed": "突破后持续站稳",
        "BC volume spike": "BC 放量冲顶确认",
        "UT reversal": "UT 上冲回落确认",
        "UTAD reversal": "UTAD 假突破后回落",
        "UTAD volume expand": "UTAD 高位放量",
        "Decreasing demand": "TR 后半段买盘衰减",
        "SOW volume confirm": "SOW 放量破位确认",
        "LPSY holds supply": "LPSY 反弹受阻",
        "Breakdown confirmed": "跌破后持续走弱",
    }
    return mapping.get(evidence_type, evidence_type)


def _confidence_prefix(confidence_level: str) -> str:
    """Return a qualifying prefix based on confidence level."""
    mapping = {
        ConfidenceLevel.HIGH.value: "",
        ConfidenceLevel.MEDIUM.value: "(中等确信) ",
        ConfidenceLevel.LOW.value: "(低确信, 需确认) ",
        ConfidenceLevel.UNLIKELY.value: "(证据不足, 仅供参考) ",
        ConfidenceLevel.AMBIGUOUS.value: "(方向不明) ",
    }
    return mapping.get(confidence_level, "")


def _synthesize_context(result: dict, output: WorkflowOutput) -> dict:
    """Final reconciliation: ensure all output fields are mutually consistent."""
    phase = output.phase
    if not phase:
        return result

    ca = result.get("confidence_axes", {})
    bias = ca.get("directional_bias", 0.0)

    # If scenario exists, align bias direction with primary scenario
    scenarios = output.context_document.scenarios if output.context_document else []
    if scenarios:
        primary = scenarios[0]["label"].lower()
        if "bearish" in primary or "down" in primary or "markdown" in primary:
            if bias > 0.2:
                ca["directional_bias"] = round(max(bias * 0.3, -0.1), 2)
        elif "bullish" in primary or "up" in primary or "markup" in primary:
            if bias < -0.2:
                ca["directional_bias"] = round(min(bias * 0.3, 0.1), 2)

    result["confidence_axes"] = ca
    return result


def _build_conclusion(output: WorkflowOutput, info: dict, confidence_level: str) -> str:
    """基于证据链构建推演结论. 低确信时避免叙事偏差."""
    phase = output.phase
    events = [e.type for e in output.events]
    prefix = _confidence_prefix(confidence_level)

    # Sub-phase context
    wp = phase.wyckoff_phase
    wp_desc = ""
    if wp:
        wp_info = WYCKOFF_PHASE_NARRATIVE.get(wp, {})
        wp_desc = wp_info.get("desc", "")

    # Non-Wyckoff structures — direction-aware
    if phase.current == Phase.TREND_CONTINUATION_CONSOLIDATION.value:
        trend_dir = ""
        if output.trend:
            if output.trend.direction == "uptrend":
                trend_dir = "偏多"
            elif output.trend.direction == "downtrend":
                trend_dir = "偏空"
        adx = output.market_environment.adx_14 if output.market_environment else 0
        if trend_dir:
            strength = "弱势" if adx < 25 else ""
            return f"当前为{trend_dir}背景下的{strength}整理结构, 非经典威科夫吸筹/派发。关注整理结束后的方向选择。"
        return "当前结构为趋势中的整理, 大方向中性。威科夫结构特征较弱, 以一般市场结构分析为主。"

    if phase.current == Phase.NON_WYCKOFF_RANGE.value:
        return "价格横盘但不具备威科夫特征 (缺少高潮事件、自动反弹等关键信号)。"

    # 失效结构: 中性陈述, 不解读意图
    if phase.is_failed:
        prev = phase.previous_phase or "未知"
        return (
            f"{prev} 结构已失效 ({phase.transition_event}). "
            f"当前状态: {info.get('label', phase.current)}. "
            f"需重新评估结构方向。"
        )

    # 低确信: 避免确定性判断
    if confidence_level in (
        ConfidenceLevel.LOW.value, ConfidenceLevel.UNLIKELY.value,
        ConfidenceLevel.AMBIGUOUS.value,
    ) or phase.confidence <= 0.2:
        base = "当前结构证据不足, 主力意图不明确。"
        if phase.counter_evidence and phase.counter_evidence.score > 0:
            alt_name = phase.counter_evidence.alternative
            base += f" 另一种可能是 {alt_name} (score: {phase.counter_evidence.score:.2f})."
        if wp_desc:
            base += f" {wp_desc}."
        base += " 建议观望, 等待更多信号确认。"
        return f"{prefix}{base}"

    # 正常结论
    if phase.current == Phase.ACCUMULATION.value:
        if "SOS" in events:
            return f"{prefix}主力可能已结束吸筹, 正在测试突破。若站稳阻力位, 即将进入 Markup。"
        if "SPRING" in events:
            return f"{prefix}Spring 已出现, 主力可能正在完成最后的洗盘。等待 SOS 确认突破。"
        if "ST" in events:
            return f"{prefix}主力仍在吸筹区间内反复震荡。等待 Spring 或 SOS 信号。"
        return f"{prefix}主力正在低位收集筹码, 但关键信号尚未出现。保持观察。"

    elif phase.current == Phase.MARKUP.value:
        return f"{prefix}主力正在推高价格。关注 LPS 回踩是否守住支撑, 以及成交量是否配合。"

    elif phase.current == Phase.DISTRIBUTION.value:
        if "UTAD" in events:
            return f"{prefix}UTAD 假突破已出现, 主力可能正在出货。关注 SOW 确认破位。"
        if "SOW" in events:
            return f"{prefix}弱势信号已确认, 主力出货接近尾声。即将进入 Markdown。"
        return f"{prefix}主力正在高位派发筹码。保持警惕, 关注破位信号。"

    elif phase.current == Phase.MARKDOWN.value:
        return f"{prefix}主力正在打压出货或已离场。等待新的吸筹结构出现。"

    elif phase.current == Phase.FAILED_ACCUMULATION.value:
        return (
            f"吸筹结构已失败 ({phase.transition_event}). "
            f"突破未能持续, 价格回落至区间内。需重新评估是否转为派发结构。"
        )

    elif phase.current == Phase.FAILED_REDISTRIBUTION.value:
        return (
            f"派发结构已失败 ({phase.transition_event}). "
            f"跌破未能持续, 价格反弹回区间内。需重新评估是否转为吸筹结构。"
        )

    else:
        return f"{prefix}多空力量均衡, 主力意图不明。等待结构清晰后再做判断。"


# ─── L3: Context Document Generator ────────────────────────────────

def generate_context_document(
    output: WorkflowOutput, structural_ctx: dict,
) -> ContextDocument:
    """Generate structured context document for LLM consumption.

    Reads existing interpret() output + structural context, packages
    into a ContextDocument with structured JSON + weighted scenarios.
    """
    # Get existing interpretation
    interp = interpret(output)

    # Build structured features summary
    raw_features = {
        "trend": output.trend.to_dict() if output.trend else {},
        "trading_range": output.trading_range.to_dict() if output.trading_range else {},
        "volume": output.volume_features.to_dict() if output.volume_features else {},
        "structure": output.structure_features.to_dict() if output.structure_features else {},
        "follow_through": output.follow_through_features.to_dict() if output.follow_through_features else {},
    }

    # Weekly context for LLM
    weekly_ctx = output.weekly_context if output.weekly_context else None

    # Key events with confidence
    key_events = []
    for e in output.events:
        key_events.append({
            "type": e.type,
            "date": e.date,
            "price": float(e.price),
            "volume_spike": bool(e.volume_spike),
        })
    for ec in output.event_candidates:
        key_events.append({
            "type": ec.type,
            "date": ec.date,
            "price": float(ec.price),
            "confidence": float(ec.confidence),
            "reasoning": ec.reasoning,
        })

    # Confidence breakdown
    confidence_breakdown = {}
    if output.phase and output.phase.confidence_axes:
        ca = output.phase.confidence_axes
        confidence_breakdown = {
            "structure_clarity": ca.structure_clarity,
            "directional_bias": ca.directional_bias,
            "wyckoff_validity": ca.wyckoff_validity,
        }

    # Contradictions
    contradictions = []
    if output.phase and output.phase.conflicts:
        for c in output.phase.conflicts:
            contradictions.append({
                "description": c.description,
                "severity": c.severity,
                "evidence_for": c.evidence_for,
                "evidence_against": c.evidence_against,
            })

    # Generate scenarios
    scenarios = _generate_scenarios(output, structural_ctx)

    # Build summary narrative
    summary = interp.get("conclusion", "No analysis available.")

    return ContextDocument(
        summary=summary,
        market_environment={
            "environment": output.market_environment.environment if output.market_environment else "unknown",
            "adx_14": output.market_environment.adx_14 if output.market_environment else 0,
            "assessment": structural_ctx.get("environment_assessment", ""),
        },
        structure_assessment={
            "type": output.phase.structure_type if output.phase else "unknown",
            "phase": output.phase.current if output.phase else "unknown",
            "quality": structural_ctx.get("range_quality", ""),
            "coherence": structural_ctx.get("phase_coherence", 0.0),
        },
        key_events=key_events,
        confidence_breakdown=confidence_breakdown,
        contradictions=contradictions,
        scenarios=scenarios,
        raw_features=raw_features,
        weekly_context=weekly_ctx,
    )


def _generate_scenarios(
    output: WorkflowOutput, structural_ctx: dict,
) -> list[dict]:
    """Generate 2-3 weighted scenarios based on current analysis."""
    scenarios = []
    phase = output.phase
    if not phase:
        return scenarios

    events = [e.type for e in output.events]
    conflicts = structural_ctx.get("contradiction_level", "none")
    coherence = structural_ctx.get("phase_coherence", 0.5)

    if phase.current == Phase.ACCUMULATION.value:
        scenarios.append({
            "label": "Accumulation → Markup",
            "direction": "bullish",
            "scenario_type": "phase_transition",
            "probability": round(min(coherence + 0.1, 0.8), 2),
            "triggers": ["SOS confirmed", "breakout volume expansion"],
            "risks": ["Spring failure", "support break"],
        })
        scenarios.append({
            "label": "Failed Accumulation",
            "direction": "bearish",
            "scenario_type": "failure",
            "probability": round(max(0.3 - coherence + 0.2, 0.1), 2),
            "triggers": ["support break", "volume expansion on selloff"],
            "risks": [],
        })
        scenarios.append({
            "label": "Extended Range",
            "direction": "neutral",
            "scenario_type": "continuation",
            "probability": round(1.0 - coherence, 2),
            "triggers": [],
            "risks": ["time decay", "range-bound without resolution"],
        })

    elif phase.current == Phase.DISTRIBUTION.value:
        scenarios.append({
            "label": "Distribution → Markdown",
            "direction": "bearish",
            "scenario_type": "phase_transition",
            "probability": round(min(coherence + 0.1, 0.8), 2),
            "triggers": ["SOW confirmed", "breakdown volume"],
            "risks": ["UTAD failure", "resistance break"],
        })
        scenarios.append({
            "label": "Re-distribution",
            "direction": "bearish",
            "scenario_type": "continuation",
            "probability": round(max(0.3 - coherence + 0.15, 0.1), 2),
            "triggers": ["price returns to prior range"],
            "risks": [],
        })
        scenarios.append({
            "label": "Extended Range",
            "direction": "neutral",
            "scenario_type": "continuation",
            "probability": round(1.0 - coherence, 2),
            "triggers": [],
            "risks": ["time decay"],
        })

    elif phase.current == Phase.MARKUP.value:
        scenarios.append({
            "label": "Bullish Markup Continuation",
            "direction": "bullish",
            "scenario_type": "continuation",
            "probability": 0.65,
            "triggers": ["LPS holds", "volume continues"],
            "risks": ["exhaustion", "divergence"],
        })
        scenarios.append({
            "label": "Topping / Distribution",
            "direction": "bearish",
            "scenario_type": "reversal",
            "probability": 0.25,
            "triggers": ["climactic volume", "UT/UTAD"],
            "risks": [],
        })

    elif phase.current == Phase.MARKDOWN.value:
        scenarios.append({
            "label": "Bearish Markdown Continuation",
            "direction": "bearish",
            "scenario_type": "continuation",
            "probability": 0.60,
            "triggers": ["LPSY holds", "supply continues"],
            "risks": ["climactic bottom", "new accumulation"],
        })
        scenarios.append({
            "label": "Bottoming / Accumulation",
            "direction": "bullish",
            "scenario_type": "reversal",
            "probability": 0.30,
            "triggers": ["SC", "decreasing supply"],
            "risks": [],
        })

    else:
        # Non-Wyckoff or ambiguous — Scenario Polarity Engine
        bias = 0.0
        if phase.confidence_axes:
            bias = phase.confidence_axes.directional_bias
        trend_dir = output.trend.direction if output.trend else ""

        is_trend_structure = (
            "trend" in phase.current.lower()
            or "trend" in (phase.structure_type or "").lower()
        )

        if is_trend_structure and (bias < -0.3 or trend_dir == "downtrend"):
            # Bearish: continuation primary, reversal alternative
            scenarios.append({
                "label": "Bearish Continuation Consolidation",
                "direction": "bearish",
                "scenario_type": "continuation",
                "probability": 0.60,
                "triggers": [
                    "downside breakdown from consolidation",
                    "break below support with volume",
                ],
                "risks": ["short squeeze", "failed breakdown + recovery"],
            })
            scenarios.append({
                "label": "Bullish Reversal",
                "direction": "bullish",
                "scenario_type": "reversal",
                "probability": 0.25,
                "triggers": [
                    "reclaim above resistance",
                    "failed breakdown + recovery with volume",
                ],
                "risks": ["dead cat bounce", "bear flag continuation"],
            })

        elif is_trend_structure and (bias > 0.3 or trend_dir == "uptrend"):
            # Bullish: continuation primary, reversal alternative
            scenarios.append({
                "label": "Bullish Continuation Consolidation",
                "direction": "bullish",
                "scenario_type": "continuation",
                "probability": 0.60,
                "triggers": [
                    "upside breakout from consolidation",
                    "break above resistance with volume",
                ],
                "risks": ["false breakout", "distribution forming"],
            })
            scenarios.append({
                "label": "Bearish Reversal",
                "direction": "bearish",
                "scenario_type": "reversal",
                "probability": 0.25,
                "triggers": [
                    "failure at resistance + rejection",
                    "climactic top with supply absorption",
                ],
                "risks": ["shakeout before continuation"],
            })

        elif is_trend_structure:
            # Trend structure but neutral bias — both directions possible
            scenarios.append({
                "label": "Range Resolution (up)",
                "direction": "bullish",
                "scenario_type": "breakout",
                "probability": 0.40,
                "triggers": ["volume expansion above resistance"],
                "risks": ["false breakout"],
            })
            scenarios.append({
                "label": "Range Resolution (down)",
                "direction": "bearish",
                "scenario_type": "breakdown",
                "probability": 0.35,
                "triggers": ["volume expansion below support"],
                "risks": ["false breakdown"],
            })

        else:
            # Pure range — bidirectional
            scenarios.append({
                "label": "Range Resolution (up)",
                "direction": "bullish",
                "scenario_type": "breakout",
                "probability": 0.40,
                "triggers": ["volume expansion above resistance"],
                "risks": ["false breakout"],
            })
            scenarios.append({
                "label": "Range Resolution (down)",
                "direction": "bearish",
                "scenario_type": "breakdown",
                "probability": 0.35,
                "triggers": ["volume expansion below support"],
                "risks": ["false breakdown"],
            })

    # Normalize probabilities
    total = sum(s["probability"] for s in scenarios)
    if total > 0:
        for s in scenarios:
            s["probability"] = round(s["probability"] / total, 2)

    return scenarios
