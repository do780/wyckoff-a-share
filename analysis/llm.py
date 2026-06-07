"""L4: LLM Reasoning Engine.

Probabilistic multi-scenario reasoning using Claude API.
Reads config from llm_config.json. Graceful fallback if unavailable.
"""

import json
import os
import re
import tempfile
from pathlib import Path

from engine.cache import _NumpyEncoder
from engine.types import ContextDocument, LLMReasoningResult

CONFIG_PATH = Path(__file__).parent.parent / "llm_config.json"
DEFAULT_CONFIG = {
    "api_key": "",
    "base_url": "",
    "model": "mimo-v2-pro",
    "max_tokens": 512,
}
ENV_OVERRIDES = {
    "api_key": "LLM_API_KEY",
    "base_url": "LLM_BASE_URL",
    "model": "LLM_MODEL",
    "max_tokens": "LLM_MAX_TOKENS",
}


def load_llm_config() -> dict:
    """Load LLM config from llm_config.json, fallback to defaults."""
    config = DEFAULT_CONFIG.copy()
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                config.update(saved)
        except (json.JSONDecodeError, OSError):
            pass

    for key, env_name in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value in (None, ""):
            continue
        if key == "max_tokens":
            try:
                config[key] = int(value)
            except ValueError:
                continue
        else:
            config[key] = value

    return config


def save_llm_config(config: dict) -> None:
    """Save LLM config to llm_config.json."""
    CONFIG_PATH.parent.mkdir(exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=CONFIG_PATH.parent,
            prefix=f"{CONFIG_PATH.stem}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_name = f.name
            json.dump(config, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_name, CONFIG_PATH)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


# ─── Preprocessing ─────────────────────────────────────────────────

def _preprocess_summary(ctx_doc: ContextDocument) -> dict:
    """Extract only essential summary fields for LLM — not raw_features.

    Keeps: trend direction, HH/HL/LH/LL pattern, S/R levels,
    breakout quality, volume bias, weekly trend, scenario probabilities.
    """
    doc = ctx_doc.to_dict()

    # Trend summary
    trend_info = doc.get("raw_features", {}).get("trend", {})
    trend_summary = {
        "direction": trend_info.get("direction", ""),
        "strength": trend_info.get("strength", ""),
        "swing_structure": trend_info.get("swing_structure", ""),
    }

    # TR summary
    tr_info = doc.get("raw_features", {}).get("trading_range", {})
    tr_summary = {
        "support": tr_info.get("support", 0),
        "resistance": tr_info.get("resistance", 0),
        "height_pct": round(tr_info.get("height", 0) / tr_info.get("support", 1) * 100, 1) if tr_info.get("support", 0) > 0 else 0,
        "quality": tr_info.get("environment_quality", ""),
    }

    # Volume bias
    vol_info = doc.get("raw_features", {}).get("volume", {})
    vol_summary = {
        "volume_trend": vol_info.get("volume_trend", ""),
        "spike_ratio": vol_info.get("spike_ratio", 0),
    }

    # Structure
    struct_info = doc.get("raw_features", {}).get("structure", {})
    struct_summary = {
        "compression_detected": struct_info.get("compression_detected", False),
        "higher_highs": struct_info.get("higher_highs", False),
    }

    # Scenarios — just label + probability
    scenarios_summary = []
    for s in doc.get("scenarios", []):
        scenarios_summary.append({
            "label": s.get("label", ""),
            "direction": s.get("direction", ""),
            "probability": s.get("probability", 0),
        })

    # Weekly context
    weekly = doc.get("weekly_context", {}) or {}

    # Events — just type + date
    events_summary = []
    for e in doc.get("key_events", []):
        events_summary.append({
            "type": e.get("type", ""),
            "date": e.get("date", ""),
        })

    return {
        "market_environment": doc.get("market_environment", {}),
        "structure_assessment": doc.get("structure_assessment", {}),
        "engine_phase": doc.get("structure_assessment", {}).get("phase", "unknown"),
        "trend": trend_summary,
        "tr_range": tr_summary,
        "volume": vol_summary,
        "structure": struct_summary,
        "weekly_context": weekly,
        "events": events_summary,
        "scenarios": scenarios_summary,
        "confidence_breakdown": doc.get("confidence_breakdown", {}),
    }


# ─── Sanitization & Validation ─────────────────────────────────────

def _sanitize_output(text: str) -> str:
    """Strip markdown fences, AI Analysis prefixes, thought/reasoning blocks."""
    if not text:
        return text

    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    text = re.sub(r"\n?```\s*$", "", text.strip())

    # Strip common AI prefixes (case-insensitive)
    prefixes = [
        r"(?i)^AI Analysis:\s*",
        r"(?i)^分析结果:\s*",
        r"(?i)^Result:\s*",
        r"(?i)^Output:\s*",
        r"(?i)^JSON:\s*",
    ]
    for p in prefixes:
        text = re.sub(p, "", text)

    # Remove system prompt echo — mimo model echoes back the prompt before JSON
    # Strip lines containing prompt-echo markers
    echo_patterns = [
        r"用户要求我作为.*?分析",
        r"输出JSON分类",
        r"phase必须是以下之一",
        r"phase取值必须是",
        r"日线周线方向一致时",
        r"只输出JSON",
        r"(?i)first[,.]?\s+the user",
        r"(?i)i need to output only",
        r"(?i)the required JSON",
        r"(?i)recalling the task",
        r"(?i)now[,.]?\s+recalling",
        r"(?i)Required JSON keys:",
        r"(?i)Return ONLY the JSON",
        r"(?i)Classify this stock",
    ]
    for p in echo_patterns:
        text = re.sub(p, "", text)
    # Remove lines that are now empty or just punctuation after stripping
    lines = text.split("\n")
    lines = [l for l in lines if l.strip() and not re.match(r'^[\s,;，。、]+$', l.strip())]
    text = "\n".join(lines)

    # Remove echoed example/format JSON from user prompt
    # Pattern: {"structure":"拉升","phase":"markup",...} (the format specification)
    text = re.sub(
        r'\{"structure"\s*:\s*"(拉升|下跌|吸筹|派发|整理)"\s*,\s*"phase"\s*:\s*"(markup|markdown|accumulation|distribution|consolidation)"[^}]*\}',
        '', text,
    )
    # Also remove format description like "structure (拉升/下跌/吸筹/派发/整理)"
    text = re.sub(r'structure\s*\([^)]*拉升[^)]*\)', '', text)
    text = re.sub(r'phase\s*\([^)]*markup[^)]*\)', '', text)
    text = re.sub(r'signal\s*\([^)]*买入[^)]*\)', '', text)

    # Remove thinking/reasoning blocks that leak through
    # Pattern: <tag>...</tag> blocks
    text = re.sub(r"<(think|thought|reasoning|analysis)[^>]*>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Pattern: lines starting with thought:/reasoning:/analysis:
    text = re.sub(r"(?m)^(thought|reasoning|analysis):\s*.*$", "", text, flags=re.IGNORECASE)

    return text.strip()


def _extract_json(text: str) -> str:
    """Extract JSON object from text, handling prompt echo and surrounding content."""
    # Strategy 1: regex for {"structure": ... "confidence": ...}
    # Match from "structure" key to avoid picking up echoed prompt JSON
    match = re.search(
        r'\{\s*"structure"\s*:.*?"confidence"\s*:\s*[\d.]+\s*\}',
        text, re.DOTALL,
    )
    if match:
        return match.group(0)

    # Strategy 2: find all top-level {...} blocks, pick one with structure key
    candidates = []
    depth = 0
    in_string = False
    escaped = False
    start = -1

    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == '\\' and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
        elif not in_string:
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start != -1:
                    candidates.append(text[start:i + 1])
                    start = -1

    for c in candidates:
        if '"structure"' in c and '"confidence"' in c:
            return c

    if candidates:
        return candidates[-1]

    # Strategy 3: first { to last }
    s = text.find("{")
    e = text.rfind("}")
    if s != -1 and e > s:
        return text[s:e + 1]
    return text


def _validate_llm_response(data: dict) -> tuple[bool, str]:
    """Validate LLM JSON response has required fields and sane values.

    Returns (is_valid, error_message).
    """
    required = ["structure", "phase", "signal", "confidence"]
    for key in required:
        if key not in data:
            return False, f"missing required field: {key}"

    # Validate signal values
    valid_signals = {"做多", "做空", "观望", "买入", "卖出"}
    if data["signal"] not in valid_signals:
        return False, f"invalid signal: {data['signal']}"

    # Validate phase values — must be a market stage, not a Wyckoff sub-phase
    valid_phases = {"markup", "markdown", "accumulation", "distribution", "consolidation",
                    "拉升", "下跌", "吸筹", "派发", "整理"}
    if data["phase"] not in valid_phases:
        return False, f"invalid phase: {data['phase']} (must be one of {valid_phases})"

    # Validate confidence is 0-1
    try:
        conf = float(data["confidence"])
        if not (0.0 <= conf <= 1.0):
            return False, f"confidence out of range: {conf}"
    except (TypeError, ValueError):
        return False, f"confidence not a number: {data['confidence']}"

    return True, ""


# ─── System Prompt ─────────────────────────────────────────────────

def _build_system_prompt() -> str:
    """Build minimal system prompt — format instructions live in user message."""
    return (
        "You are a JSON-only API. Output ONLY valid JSON. Never output text, explanation, or reasoning."
    )


def _build_user_prompt(ctx_doc: ContextDocument) -> str:
    """Build user prompt: data + format + example."""
    summary = _preprocess_summary(ctx_doc)
    data_text = json.dumps(summary, ensure_ascii=False, indent=2, cls=_NumpyEncoder)
    return (
        f"Classify this stock data into Wyckoff structure.\n\n"
        f"Data:\n{data_text}\n\n"
        f"CRITICAL RULES:\n"
        f"- Check confidence_breakdown first. If wyckoff_validity < 0.2, signal MUST be '观望' (neutral).\n"
        f"- If engine_phase is 'AMBIGUOUS' or confidence is low, signal MUST be '观望'.\n"
        f"- If trend.direction is 'downtrend' AND wyckoff_validity >= 0.2, phase is 'markdown' (下跌).\n"
        f"- If trend.direction is 'uptrend' AND wyckoff_validity >= 0.2, phase is 'markup' (拉升).\n"
        f"- Only use 'accumulation' (吸筹) or 'distribution' (派发) when price is INSIDE a trading range AND wyckoff_validity >= 0.3.\n"
        f"- Phase A/B/C/D/E are Wyckoff sub-phases within a trading range. Do NOT output them when trend is active.\n"
        f"- structure must match phase: 下跌=markdown, 拉升=markup, 吸筹=accumulation, 派发=distribution, 整理=consolidation\n"
        f"- signal: 做空/卖出 ONLY when wyckoff_validity >= 0.3 AND phase=markdown, 做多/买入 when wyckoff_validity >= 0.3 AND phase=markup, 观望 otherwise\n\n"
        f"Required JSON keys: structure (拉升/下跌/吸筹/派发/整理), "
        f"phase (markup/markdown/accumulation/distribution/consolidation), "
        f"signal (买入/卖出/观望), confidence (0.0-1.0)\n"
        f"Return ONLY the JSON object, nothing else."
    )


# ─── Main Entry ────────────────────────────────────────────────────

def reason_with_llm(
    ctx_doc: ContextDocument, ts_code: str,
) -> LLMReasoningResult:
    """Perform contextual interpretation using Claude API.

    Returns LLMReasoningResult with structured classification.
    Falls back gracefully if API is unavailable.
    """
    config = load_llm_config()
    api_key = config.get("api_key", "")
    if not api_key:
        return LLMReasoningResult(raw_response="llm_unavailable")

    try:
        import anthropic

        client_kwargs = {"api_key": api_key}
        base_url = config.get("base_url", "")
        if base_url:
            client_kwargs["base_url"] = base_url

        client = anthropic.Anthropic(**client_kwargs)

        system_prompt = _build_system_prompt()
        user_prompt = _build_user_prompt(ctx_doc)

        response = client.messages.create(
            model=config.get("model", "mimo-v2-pro"),
            max_tokens=config.get("max_tokens", 2048),
            temperature=0.1,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": "{"},
            ],
        )

        # Extract text from response blocks
        raw_text = _extract_response_text(response)
        if not raw_text:
            block_types = [type(b).__name__ for b in response.content]
            return LLMReasoningResult(
                raw_response=f"llm_error: no text block in response (blocks: {block_types})"
            )

        # Only prepend prefill if response doesn't already start with JSON
        if not raw_text.lstrip().startswith('{'):
            raw_text = '{' + raw_text

        # Pipeline: sanitize → extract JSON → parse → validate → retry if needed
        result = _process_llm_output(raw_text, client, config, system_prompt, user_prompt)

        # Confidence guard: override signal when engine confidence is low
        wyckoff_val = ctx_doc.confidence_breakdown.get("wyckoff_validity", 0.0)
        engine_phase = ctx_doc.structure_assessment.get("phase", "")
        if wyckoff_val < 0.2 or engine_phase == "AMBIGUOUS":
            result.suggested_action = "观望"

        result.prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"
        return result

    except ImportError:
        return LLMReasoningResult(raw_response="llm_unavailable: anthropic package not installed")
    except Exception as e:
        return LLMReasoningResult(raw_response=f"llm_error: {e}")


def _extract_response_text(response) -> str:
    """Extract text content from API response, handling TextBlock and ThinkingBlock."""
    raw_text = ""
    for block in response.content:
        if type(block).__name__ == "TextBlock":
            raw_text = block.text
            break
    if not raw_text:
        for block in response.content:
            if type(block).__name__ == "ThinkingBlock":
                try:
                    raw_text = block.thinking
                except AttributeError:
                    pass
                break
    return raw_text


def _process_llm_output(
    raw_text: str, client, config: dict, system_prompt: str, user_prompt: str,
) -> LLMReasoningResult:
    """Sanitize, extract, parse, validate LLM output. Retry once on failure."""
    # First attempt: sanitize → extract → parse
    sanitized = _sanitize_output(raw_text)
    json_text = _extract_json(sanitized)

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        # Try fixing truncated JSON
        fixed = _try_fix_truncated_json(json_text)
        try:
            data = json.loads(fixed)
        except json.JSONDecodeError:
            # Retry: ask LLM to fix
            return _retry_llm_parse(raw_text, client, config, system_prompt, user_prompt)

    # Validate
    is_valid, error = _validate_llm_response(data)
    if not is_valid:
        # Retry on validation failure
        return _retry_llm_parse(raw_text, client, config, system_prompt, user_prompt, error)

    # Normalize phase to English for downstream consistency
    phase_map = {
        "拉升": "markup", "下跌": "markdown", "吸筹": "accumulation",
        "派发": "distribution", "整理": "consolidation",
    }
    phase = phase_map.get(data["phase"], data["phase"])

    return LLMReasoningResult(
        primary_scenario=f"{data['structure']} ({phase})",
        primary_confidence=float(data["confidence"]),
        suggested_action=data["signal"],
        raw_response=raw_text,
    )


def _retry_llm_parse(
    original_text: str, client, config: dict,
    system_prompt: str, user_prompt: str, error: str = "",
) -> LLMReasoningResult:
    """One retry: ask LLM to output valid JSON only."""
    try:
        fix_prompt = (
            f"Output ONLY valid JSON. "
            '{"structure":"拉升","phase":"markup","signal":"买入","confidence":0.7}'
        )
        response = client.messages.create(
            model=config.get("model", "mimo-v2-pro"),
            max_tokens=256,
            temperature=0.1,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": original_text[-200:] if len(original_text) > 200 else original_text},
                {"role": "user", "content": fix_prompt},
                {"role": "assistant", "content": "{"},
            ],
        )
        retry_text = _extract_response_text(response) or ""
        if len(retry_text) < 5:
            return LLMReasoningResult(raw_response=original_text)

        # Only prepend prefill if response doesn't already start with JSON
        if not retry_text.lstrip().startswith('{'):
            retry_text = '{' + retry_text
        sanitized = _sanitize_output(retry_text)
        json_text = _extract_json(sanitized)
        data = json.loads(json_text)

        is_valid, err2 = _validate_llm_response(data)
        if not is_valid:
            return LLMReasoningResult(raw_response=original_text)

        return LLMReasoningResult(
            primary_scenario=f"{data['structure']} ({data['phase']})",
            primary_confidence=float(data["confidence"]),
            suggested_action=data["signal"],
            raw_response=retry_text,
        )
    except Exception:
        return LLMReasoningResult(raw_response=original_text)


def _try_fix_truncated_json(text: str) -> str:
    """Try to fix truncated JSON by closing open brackets/quotes."""
    if not text:
        return text

    if text[-1] in '}]':
        return text

    depth = 0
    in_string = False
    escaped = False

    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == '\\' and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
        elif not in_string:
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
            elif ch == '[':
                depth += 1
            elif ch == ']':
                depth -= 1

    result = text
    if in_string:
        result += '"'
    result += '}' * max(depth, 0)

    return result
