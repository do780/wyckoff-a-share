"""Wyckoff Structure Analyzer — Streamlit Dashboard."""

import html

import streamlit as st

from engine.workflow import run_workflow
from engine.types import Phase, ConfidenceLevel, MarketEnvironment, MarketStructure
from engine.cache import clear_old_cache
from analysis.interpreter import interpret
from charts.plot import build_chart
from data.fetcher import MarketData


st.set_page_config(page_title="Wyckoff Analyzer", layout="wide")

st.markdown("""
<style>
[data-testid="stMetricValue"] {
    white-space: normal !important;
    overflow: visible !important;
    word-break: break-word !important;
    font-size: 1.1rem !important;
    line-height: 1.5 !important;
    max-height: none !important;
    height: auto !important;
}
[data-testid="stMetricDelta"], [data-testid="stMetricLabel"], [data-testid="stMetric"] {
    white-space: normal !important;
    overflow: visible !important;
    max-height: none !important;
    height: auto !important;
}
[data-testid="stMetric"] > div { overflow: visible !important; height: auto !important; }
.right-panel { background: #1e1e1e; color: #e0e0e0; padding: 16px; border-radius: 8px; }
.right-panel h3 { color: #90caf9; font-size: 1rem; margin-top: 16px; border-bottom: 1px solid #333; padding-bottom: 4px; }
.right-panel .value { color: #fff; font-weight: 600; }
.right-panel .label { color: #999; font-size: 0.85rem; }
.right-panel .risk { color: #ef5350; }
.right-panel .bull { color: #66bb6a; }
.right-panel .neutral { color: #ffa726; }
</style>
<script>
const observer = new MutationObserver(() => {
    const btn = document.querySelector('[data-testid="collapsedControl"]');
    if (btn) { btn.click(); observer.disconnect(); }
});
observer.observe(document.body, { childList: true, subtree: true });
</script>
""", unsafe_allow_html=True)

# ─── LLM 配置侧边栏 ──────────────────────────────────────────────
from analysis.llm import load_llm_config, save_llm_config

_llm_conf = load_llm_config()
with st.sidebar:
    st.header("LLM Config")
    _api_key = st.text_input("API Key", value=_llm_conf.get("api_key", ""), type="password")
    _base_url = st.text_input("Base URL", value=_llm_conf.get("base_url", ""))
    _model = st.text_input("Model", value=_llm_conf.get("model", "mimo-v2-pro"))
    _max_tokens = st.number_input("Max Tokens", value=_llm_conf.get("max_tokens", 2048), min_value=256, max_value=8192, step=256)
    if st.button("Save Config", type="primary", use_container_width=True):
        save_llm_config({"api_key": _api_key, "base_url": _base_url, "model": _model, "max_tokens": _max_tokens})
        st.success("Saved!")

# ─── Top: Search ──────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
with c1:
    ts_code = st.text_input("Stock Code", value="600519.SH", placeholder="e.g. 000001.SZ")
with c2:
    lookback = st.selectbox("Lookback", ["6 Months", "1 Year", "2 Years", "3 Years"], index=1)
    lookback_map = {"6 Months": 180, "1 Year": 365, "2 Years": 730, "3 Years": 1095}
with c3:
    st.write("")
    st.write("")
    analyze = st.button("Analyze", type="primary", use_container_width=True)
with c4:
    st.write("")
    st.write("")
    use_ai = st.checkbox("AI Analysis", value=False)


if analyze and ts_code:
    if not ("." in ts_code and ts_code.split(".")[-1] in ("SZ", "SH")):
        st.error("Invalid format. Use: 000001.SZ or 600519.SH")
        st.stop()

    with st.spinner(f"Analyzing {ts_code}..."):
        try:
            clear_old_cache()
            output = run_workflow(ts_code, lookback_days=lookback_map[lookback], enable_llm=use_ai)
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    # Status checks
    if output.status == "insufficient_data":
        st.warning("Insufficient data (< 60 trading days).")
        st.stop()
    if output.status.startswith("data_error"):
        st.error(f"Data fetch failed: {output.status}")
        st.stop()
    if output.status == "volatile_environment":
        env_info = output.market_environment
        st.warning(f"Market is volatile/noisy (ADX: {env_info.adx_14:.1f}, ATR ratio: {env_info.atr_ratio:.2f}).")
        st.stop()
    if output.status == "no_structure":
        st.info("No clear trading range detected.")
        st.stop()

    # Info banners
    if output.status == "trend_continuation":
        st.info("Market is trending. Detected consolidation is a trend pullback, not a Wyckoff structure.")
    if output.status == "trend_active":
        trend_dir = output.trend.direction if output.trend else "unknown"
        trend_str = output.trend.strength if output.trend else "unknown"
        st.info(f"Strong {trend_dir} ({trend_str}). No consolidation — active trend phase.")
    if output.status == "non_wyckoff":
        st.info("Range detected but no Wyckoff structure. Showing general consolidation analysis.")
    if output.status == "no_wyckoff_structure":
        st.info("Range detected but lacks Wyckoff characteristics (quality: noise).")
    if output.status == "ambiguous":
        st.warning("Structure is ambiguous — insufficient evidence for classification.")
    if output.status == "failed":
        st.warning("Structure has FAILED. Showing analysis for historical context.")
    if getattr(output, "_from_cache", False):
        st.caption("Used cached result (same-day).")

    interp = interpret(output)

    # AI status badge
    if use_ai:
        if output.llm_reasoning and output.llm_reasoning.primary_scenario:
            st.success("AI Analysis: OK")
        elif output.llm_reasoning and "llm_unavailable" in (output.llm_reasoning.raw_response or ""):
            st.warning("AI Analysis: API 未配置或不可用")
        elif output.llm_reasoning:
            st.error(f"AI Analysis: 调用失败 — {(output.llm_reasoning.raw_response or 'unknown')[:120]}")
        else:
            st.error("AI Analysis: 未返回结果")

    # ─── Center + Right Layout ──────────────────────────────────────
    col_chart, col_right = st.columns([3, 1])

    # ─── Center: K-line Chart ───────────────────────────────────────
    with col_chart:
        try:
            # Reuse DataFrames from workflow if available, otherwise fetch
            daily = output._daily
            weekly = output._weekly
            if daily is None:
                md = MarketData(ts_code, lookback_days=lookback_map[lookback])
                daily = md.daily
                weekly = md.weekly
            fig = build_chart(output, daily, df_weekly=weekly)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Chart error: {e}")

    # ─── Right Panel: Dark Themed Analysis ──────────────────────────
    with col_right:
        # Build right panel HTML
        parts = []

        # --- Weekly Context Card ---
        wc_html = ""
        if output.weekly_context:
            wc = output.weekly_context
            wc_html = f'<span class="value">{html.escape(wc.phase)}</span>'
            wc_html += f'<br><span class="label">Weekly Trend</span> <span class="value">{html.escape(wc.trend)}</span>'
            risk_cls = "risk" if wc.risk == "高" else ("neutral" if wc.risk == "中" else "bull")
            wc_html += f'<br><span class="label">Weekly Risk</span> <span class="{risk_cls}">{html.escape(wc.risk)}</span>'
            if wc.adx > 0:
                wc_html += f'<br><span class="label">ADX</span> {wc.adx:.1f}'
        else:
            wc_html = '<span class="label">No weekly data</span>'
        parts.append(f"<h3>Weekly Context</h3>{wc_html}")

        # --- Daily Structure ---
        struct = ""
        if interp.get("structure_type_label"):
            struct += f'<span class="value">{html.escape(interp["structure_type_icon"])} {html.escape(interp["structure_type_label"])}</span>'
        if interp.get("phase_label"):
            struct += f'<br><span class="label">Phase: {html.escape(interp["phase_label"])}</span>'
        if interp.get("phase_action"):
            struct += f'<br><span class="label">{html.escape(interp["phase_action"])}</span>'
        parts.append(f"<h3>Daily Structure</h3>{struct}")

        # --- Confidence ---
        ca = interp.get("confidence_axes", {})
        clarity = ca.get("structure_clarity", 0)
        bias = ca.get("directional_bias", 0)
        validity = ca.get("wyckoff_validity", 0)
        bias_cls = "bull" if bias > 0.1 else ("risk" if bias < -0.1 else "neutral")
        bias_lbl = "偏多" if bias > 0.1 else ("偏空" if bias < -0.1 else "中性")
        conf_html = f"""
        <span class="label">结构清晰度</span> <span class="value">{clarity:.0%}</span><br>
        <span class="label">方向偏差</span> <span class="{bias_cls}">{bias_lbl} ({bias:+.2f})</span><br>
        <span class="label">威科夫有效性</span> <span class="value">{validity:.0%}</span>
        """
        parts.append(f"<h3>Confidence</h3>{conf_html}")

        # --- Risks ---
        risks_html = ""
        if interp.get("counter_narrative"):
            risks_html += f'<span class="risk">{html.escape(interp["counter_narrative"][:100])}</span><br>'
        if interp.get("risk_summary") and interp["risk_summary"] != "无显著风险":
            risks_html += f'<span class="risk">{html.escape(interp["risk_summary"])}</span>'
        if not risks_html:
            risks_html = '<span class="label">无显著风险信号</span>'
        parts.append(f"<h3>Risks</h3>{risks_html}")

        # --- Projection ---
        proj_html = ""
        if output.effect and output.effect.moderate > 0:
            eff = output.effect
            proj_html = f"""
            <span class="label">保守目标</span> <span class="value">{eff.conservative:.2f}</span><br>
            <span class="label">中性目标</span> <span class="value">{eff.moderate:.2f}</span><br>
            <span class="label">激进目标</span> <span class="value">{eff.aggressive:.2f}</span><br>
            <span class="label">进度</span> <span class="value">{eff.progress_pct:.0f}%</span>
            """
        elif interp.get("target_zone") and interp["target_zone"] != "无目标投影":
            proj_html = f'<span class="value">{html.escape(interp["target_zone"])}</span>'
        else:
            proj_html = '<span class="label">无目标投影</span>'
        parts.append(f"<h3>Projection</h3>{proj_html}")

        # --- Invalidation ---
        inv_html = ""
        if output.invalidation and output.invalidation.status in ("active", "trailing"):
            inv = output.invalidation
            cls = "risk" if inv.triggered else "neutral"
            status_text = "TRIGGERED" if inv.triggered else ("TRAILING" if inv.status == "trailing" else "ACTIVE")
            inv_html = f"""
            <span class="{cls}">{status_text}</span><br>
            <span class="label">失效价</span> <span class="value">{inv.price:.2f}</span><br>
            <span class="label">原因</span> {html.escape(inv.reason)}<br>
            <span class="label">距离</span> {inv.distance_pct:+.1f}%<br>
            <span class="label">时间衰减</span> {inv.days_in_tr}/{inv.decay_threshold}天
            """
        elif output.invalidation and output.invalidation.status == "expired":
            inv = output.invalidation
            inv_html = f"""
            <span class="neutral">EXPIRED</span><br>
            <span class="label">原失效价</span> <span class="value">{inv.price:.2f}</span><br>
            <span class="label">原因</span> {html.escape(inv.reason)}
            """
        else:
            inv_html = '<span class="label">无活跃失效位</span>'
        parts.append(f"<h3>Invalidation</h3>{inv_html}")

        # --- AI Analysis (dark panel) ---
        if output.llm_reasoning and output.llm_reasoning.primary_scenario:
            llm = output.llm_reasoning
            ai_html = f'<span class="value">{html.escape(llm.primary_scenario)}</span> ({llm.primary_confidence:.0%})'
            if llm.suggested_action:
                action_cn = {"long": "做多", "short": "做空", "neutral": "观望", "wait": "等待",
                             "accumulate": "建仓", "reduce": "减仓", "exit": "退出"}
                ai_html += f'<br><span class="bull">操作建议: {html.escape(action_cn.get(llm.suggested_action, llm.suggested_action))}</span>'
            if llm.key_risks:
                for risk in llm.key_risks:
                    ai_html += f'<br><span class="risk">- {html.escape(risk)}</span>'
            parts.append(f"<h3>AI Analysis</h3>{ai_html}")

        # Render right panel
        html = '<div class="right-panel">' + "\n".join(parts) + "</div>"
        st.markdown(html, unsafe_allow_html=True)

        # LLM Prompt expander (below the panel)
        if output.llm_reasoning and output.llm_reasoning.prompt:
            with st.expander("LLM Prompt"):
                st.code(output.llm_reasoning.prompt, language="markdown")

    # ─── Bottom: Event Timeline ─────────────────────────────────────
    st.divider()
    st.subheader("Event Timeline")

    if output.events or output.event_candidates:
        timeline_cols = st.columns([3, 1])
        with timeline_cols[0]:
            if output.events:
                for em in interp.get("event_meanings", []):
                    vol_tag = " 🔊" if em.get("volume_spike") else ""
                    st.write(f"**{em['type']}** ({em['cn']}) {em['date']} @ {em['price']:.2f}{vol_tag}")
                    if em.get("desc"):
                        st.caption(f"  {em['desc']}")
            else:
                st.caption("No Wyckoff events detected.")

        with timeline_cols[1]:
            if output.event_candidates:
                with st.expander("Candidates"):
                    for ec in output.event_candidates:
                        st.write(f"**{ec.type}** ({ec.confidence:.0%}) {ec.date} @ {ec.price}")
                        st.caption(ec.reasoning)
    else:
        st.caption("No events detected.")

    # ─── Evidence Chain (below timeline) ─────────────────────────────
    if interp.get("evidence_narrative") or interp.get("missing_narrative") or interp.get("counter_narrative"):
        with st.expander("Evidence Chain"):
            if interp.get("evidence_narrative"):
                for ev in interp["evidence_narrative"]:
                    st.write(f"+ {ev}")
            if interp.get("missing_narrative"):
                st.caption("Missing:")
                for me in interp["missing_narrative"]:
                    st.write(f"- {me}")
            if interp.get("counter_narrative"):
                st.warning(interp["counter_narrative"])

    # ─── Alternative Interpretation ──────────────────────────────────
    if interp.get("alternative_narrative"):
        with st.expander("Alternative Interpretation"):
            alt = interp["alternative_narrative"]
            c_a, c_b = st.columns(2)
            with c_a:
                st.metric("Primary", interp["phase_label"], delta=f"Conf: {interp['confidence_level']}")
            with c_b:
                st.metric("Alternative", alt["label"], delta=f"Conf: {alt['confidence_level']}")
            st.caption(alt["reasoning"])

    # ─── Multi-Scenario ──────────────────────────────────────────────
    if output.context_document and output.context_document.scenarios:
        with st.expander("Multi-Scenario"):
            for sc in output.context_document.scenarios:
                c_s1, c_s2 = st.columns([3, 1])
                with c_s1:
                    st.write(f"**{sc['label']}**")
                    if sc.get("triggers"):
                        st.caption(f"Triggers: {', '.join(sc['triggers'])}")
                with c_s2:
                    st.metric("Probability", f"{sc['probability']:.0%}")

elif analyze and not ts_code:
    st.error("Please enter a stock code.")
