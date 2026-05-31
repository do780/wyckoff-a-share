"""Plotly 图表渲染 — 专业 Wyckoff 可视化.

K 线 + 事件标注 + 目标区域 + 失效线 + 成交量分析 + Phase Timeline
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from engine.types import WorkflowOutput, Phase

_DATE_CUTOFF = pd.Timestamp("2000-01-01")


def _nearest_idx(date, date_to_idx: dict) -> int:
    """Find nearest daily index for a weekly date."""
    if not date_to_idx:
        return 0
    dates = sorted(date_to_idx.keys())
    best = dates[0]
    for d in dates:
        if abs((d - date).days) < abs((best - date).days):
            best = d
    return date_to_idx[best]


def _date_to_idx(date_str: str, date_to_idx: dict, df: pd.DataFrame) -> int:
    """Convert date string to sequential index, with fallback."""
    ts = pd.to_datetime(date_str, errors="coerce")
    if pd.isna(ts) or ts < _DATE_CUTOFF:
        return -1
    if ts in date_to_idx:
        return date_to_idx[ts]
    return _nearest_idx(ts, date_to_idx)

# ─── 事件样式配置 ────────────────────────────────────────────────

EVENT_MARKERS = {
    "PS":     {"symbol": "square",       "color": "#78909c", "label": "PS\n初步支撑",   "side": "below"},
    "SC":     {"symbol": "triangle-down","color": "#d32f2f", "label": "SC\n抛售高潮",  "side": "below"},
    "AR":     {"symbol": "diamond",      "color": "#ff9800", "label": "AR\n自动反弹",  "side": "above"},
    "ST":     {"symbol": "circle",       "color": "#ff9800", "label": "ST\n二次测试",  "side": "below"},
    "SPRING": {"symbol": "arrow-up",     "color": "#4caf50", "label": "SPRING\n假跌破", "side": "below"},
    "SHAKEOUT":{"symbol": "arrow-up",    "color": "#8bc34a", "label": "SHAKEOUT\n洗盘", "side": "below"},
    "SOS":    {"symbol": "star",         "color": "#2196f3", "label": "SOS\n强势信号",  "side": "above"},
    "LPS":    {"symbol": "circle",       "color": "#2196f3", "label": "LPS\n回踩支撑",  "side": "below"},
    "BC":     {"symbol": "triangle-up",  "color": "#d32f2f", "label": "BC\n买入高潮",  "side": "above"},
    "UT":     {"symbol": "triangle-up",  "color": "#ff5722", "label": "UT\n上冲回落",  "side": "above"},
    "UTAD":   {"symbol": "arrow-down",   "color": "#f44336", "label": "UTAD\n假突破",   "side": "above"},
    "SOW":    {"symbol": "star",         "color": "#f44336", "label": "SOW\n弱势信号",  "side": "below"},
    "LPSY":   {"symbol": "circle",       "color": "#f44336", "label": "LPSY\n最后供应", "side": "above"},
}


def build_chart(output: WorkflowOutput, df: pd.DataFrame, df_weekly: pd.DataFrame = None) -> go.Figure:
    """构建完整的 Wyckoff 分析图表.

    Args:
        output: WorkflowOutput with analysis results
        df: Daily OHLCV DataFrame
        df_weekly: Optional weekly OHLCV DataFrame for background MA overlay
    """

    # Defensive: filter invalid dates before rendering
    df = df.copy()
    if "trade_date" in df.columns:
        df = df.dropna(subset=["trade_date"])
        df = df[df["trade_date"] >= pd.Timestamp("1990-01-01")]

    # ─── Sequential index: remove non-trading-day gaps ─────────────
    df = df.reset_index(drop=True)
    df["idx"] = df.index
    # Date strings for hover + tick labels
    df["date_str"] = df["trade_date"].dt.strftime("%Y-%m-%d")
    date_to_idx = {d: i for i, d in enumerate(df["trade_date"])}

    # Build tick subset: ~20 evenly spaced labels
    n = len(df)
    if n > 20:
        tick_step = max(1, n // 20)
        tick_indices = list(range(0, n, tick_step))
        if tick_indices[-1] != n - 1:
            tick_indices.append(n - 1)
    else:
        tick_indices = list(range(n))
    tickvals = tick_indices
    ticktext = [df["date_str"].iloc[i] for i in tick_indices]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.72, 0.28],
        subplot_titles=("", "Volume"),
    )

    # 预计算价格区间
    price_min = float(df["low"].min())
    price_max = float(df["high"].max())
    price_range = price_max - price_min
    offset = price_range * 0.015

    # ─── 1. K 线图 (sequential index, no date gaps) ──────────────

    fig.add_trace(go.Candlestick(
        x=df["idx"],
        open=df["open"],
        high=df["high"],
        low=df["low"],
        close=df["close"],
        customdata=df["date_str"],
        name="K",
        increasing_line_color="#d32f2f",
        decreasing_line_color="#1b5e20",
        hovertemplate=(
            "%{customdata}<br>"
            "开 %{open:.2f} 高 %{high:.2f}<br>"
            "低 %{low:.2f} 收 %{close:.2f}"
            "<extra></extra>"
        ),
    ), row=1, col=1)

    # ─── 1b. Weekly MA Overlay (mapped to daily index) ──────────

    if df_weekly is not None and not df_weekly.empty:
        wk = df_weekly.copy()
        if "trade_date" in wk.columns:
            wk = wk.dropna(subset=["trade_date"])
            wk = wk[wk["trade_date"] >= _DATE_CUTOFF]
        if len(wk) >= 10:
            wk["ma10"] = wk["close"].rolling(10).mean()
            wk["ma30"] = wk["close"].rolling(30).mean()
            # Map weekly dates → nearest daily index
            wk["wk_idx"] = wk["trade_date"].apply(
                lambda d: date_to_idx.get(d, _nearest_idx(d, date_to_idx))
            )
            if wk["ma10"].notna().any():
                fig.add_trace(go.Scatter(
                    x=wk["wk_idx"], y=wk["ma10"],
                    line=dict(color="rgba(156,39,176,0.4)", width=1.5),
                    name="W-MA10", showlegend=True,
                    customdata=wk["trade_date"].dt.strftime("%Y-%m-%d"),
                    hovertemplate="%{customdata}<br>W-MA10: %{y:.2f}<extra></extra>",
                ), row=1, col=1)
            if wk["ma30"].notna().any():
                fig.add_trace(go.Scatter(
                    x=wk["wk_idx"], y=wk["ma30"],
                    line=dict(color="rgba(255,152,0,0.4)", width=1.5),
                    name="W-MA30", showlegend=True,
                    customdata=wk["trade_date"].dt.strftime("%Y-%m-%d"),
                    hovertemplate="%{customdata}<br>W-MA30: %{y:.2f}<extra></extra>",
                ), row=1, col=1)

    # ─── 2. TR 区间色块 ─────────────────────────────────────────

    tr = output.trading_range
    phase = output.phase
    tr_valid = False
    if tr and tr.found and tr.start and tr.end:
        # Validate TR boundary dates
        tr_start = pd.to_datetime(tr.start, errors="coerce")
        tr_end = pd.to_datetime(tr.end, errors="coerce")
        tr_valid = not (pd.isna(tr_start) or pd.isna(tr_end) or tr_start < _DATE_CUTOFF)

    if tr_valid:
        is_failed = phase and phase.is_failed
        is_acc = phase and phase.current in (
            Phase.ACCUMULATION.value, Phase.MARKUP.value,
        )
        is_failed_acc = phase and phase.current == Phase.FAILED_ACCUMULATION.value
        is_failed_dist = phase and phase.current == Phase.FAILED_REDISTRIBUTION.value

        if is_failed_acc or is_failed_dist:
            color = "rgba(255,152,0,0.12)"
            border_color = "#ff9800"
        elif is_acc:
            color = "rgba(76,175,80,0.08)"
            border_color = "#4caf50"
        else:
            color = "rgba(244,67,54,0.08)"
            border_color = "#f44336"

        fig.add_vrect(
            x0=_date_to_idx(tr.start, date_to_idx, df),
            x1=_date_to_idx(tr.end, date_to_idx, df),
            fillcolor=color, line_width=1, line_color=border_color,
            row=1, col=1,
        )

        fig.add_hline(
            y=tr.support, line_dash="solid", line_color="#4caf50", line_width=1,
            annotation_text=f"S {tr.support}", annotation_position="bottom left",
            row=1, col=1,
        )
        fig.add_hline(
            y=tr.resistance, line_dash="solid", line_color="#f44336", line_width=1,
            annotation_text=f"R {tr.resistance}", annotation_position="top left",
            row=1, col=1,
        )

    # ─── 2b. Structure Failed Annotation ─────────────────────────

    if phase and phase.is_failed:
        fig.add_annotation(
            x=n - 1,
            y=price_max,
            text=f"⚠ STRUCTURE FAILED: {phase.current}<br>{phase.transition_event}",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#ff9800",
            font=dict(size=12, color="#ff9800", family="Arial Black"),
            bgcolor="rgba(255,152,0,0.15)",
            bordercolor="#ff9800",
            row=1, col=1,
        )

    # ─── 4. 事件标注 ────────────────────────────────────────────

    for event in output.events:
        marker = EVENT_MARKERS.get(event.type)
        if not marker:
            continue

        ev_idx = _date_to_idx(event.date, date_to_idx, df)
        if ev_idx < 0:
            continue

        event_row = df[df["date_str"] == event.date]
        if event_row.empty:
            continue

        high = float(event_row["high"].iloc[0])
        low = float(event_row["low"].iloc[0])

        if marker["side"] == "above":
            y_pos = high + offset
        else:
            y_pos = low - offset

        fig.add_trace(go.Scatter(
            x=[ev_idx],
            y=[y_pos],
            mode="markers",
            marker=dict(
                symbol=marker["symbol"], size=13,
                color=marker["color"],
                line=dict(width=1.5, color="white"),
            ),
            name=event.type,
            showlegend=False,
            hovertext=f"{marker['label'].replace(chr(10), ' ')} @ {event.price}",
            hoverinfo="text",
        ), row=1, col=1)

        fig.add_annotation(
            x=ev_idx, y=y_pos,
            text=marker["label"].replace("\n", "<br>"),
            showarrow=False,
            font=dict(size=9, color=marker["color"], family="Arial Black"),
            xshift=0,
            yshift=12 if marker["side"] == "above" else -12,
            row=1, col=1,
        )

    # ─── 4b. Candidate Events (probabilistic, semi-transparent) ──

    if output.event_candidates:
        for ec in output.event_candidates:
            ec_idx = _date_to_idx(ec.date, date_to_idx, df)
            if ec_idx < 0:
                continue

            event_row = df[df["date_str"] == ec.date]
            if event_row.empty:
                continue

            high = float(event_row["high"].iloc[0])
            low = float(event_row["low"].iloc[0])
            # Determine side from event type
            side = "above" if "BC" in ec.type or "UT" in ec.type or "SOS" in ec.type else "below"
            y_pos = high + offset if side == "above" else low - offset

            opacity = max(0.25, ec.confidence)
            fig.add_trace(go.Scatter(
                x=[ec_idx],
                y=[y_pos],
                mode="markers",
                marker=dict(
                    symbol="diamond-open", size=10,
                    color=f"rgba(150,150,150,{opacity})",
                    line=dict(width=1, color=f"rgba(100,100,100,{opacity})", dash="dot"),
                ),
                name=ec.type,
                showlegend=False,
                hovertext=f"{ec.type} (conf={ec.confidence:.0%}) @ {ec.price}",
                hoverinfo="text",
            ), row=1, col=1)

    # ─── 5. 目标区域矩形 (Cause & Effect) ──────────────────────

    effect = output.effect
    if effect and effect.moderate > 0 and effect.conservative > 0:
        fig.add_vrect(
            x0=n - 1,
            x1=n - 1 + 30,
            fillcolor="rgba(33,150,243,0.08)",
            line_width=1, line_color="#2196f3",
            line_dash="dot",
            row=1, col=1,
        )

        fig.add_hline(
            y=effect.conservative, line_dash="dash", line_color="#4caf50", line_width=1,
            annotation_text=f"目标C {effect.conservative:.0f}",
            annotation_position="bottom right",
            row=1, col=1,
        )
        fig.add_hline(
            y=effect.moderate, line_dash="solid", line_color="#2196f3", line_width=2,
            annotation_text=f"目标M {effect.moderate:.0f}",
            annotation_position="bottom right",
            row=1, col=1,
        )
        fig.add_hline(
            y=effect.aggressive, line_dash="dash", line_color="#ff9800", line_width=1,
            annotation_text=f"目标A {effect.aggressive:.0f}",
            annotation_position="bottom right",
            row=1, col=1,
        )

    # ─── 6. 失效位线 ────────────────────────────────────────────

    inv = output.invalidation
    if inv and inv.status == "active" and inv.price > 0:
        if inv.triggered:
            fig.add_hline(
                y=inv.price, line_color="#ff1744", line_width=3,
                annotation_text=f"X TRIGGERED: {inv.reason}",
                annotation_position="top right",
                annotation_font=dict(size=12, color="#ff1744", family="Arial Black"),
                row=1, col=1,
            )
        else:
            fig.add_hline(
                y=inv.price, line_dash="dashdot", line_color="#ff1744", line_width=2.5,
                annotation_text=f"⚠ 失效 {inv.price} ({inv.reason})",
                annotation_position="top right",
                annotation_font=dict(size=11, color="#ff1744"),
                row=1, col=1,
            )

    # ─── 6b. Alternative Interpretation Line ─────────────────────

    alt = output.alternative_interpretation
    if alt and alt.phase and tr_valid:
        # Show the alternative's key level as a dashed line
        if alt.phase in (Phase.DISTRIBUTION.value, Phase.FAILED_REDISTRIBUTION.value):
            alt_level = tr.resistance
            alt_label = f"备选: {alt.phase} R={alt_level}"
        elif alt.phase in (Phase.ACCUMULATION.value, Phase.FAILED_ACCUMULATION.value):
            alt_level = tr.support
            alt_label = f"备选: {alt.phase} S={alt_level}"
        else:
            alt_level = None

        if alt_level and alt_level > 0:
            fig.add_hline(
                y=alt_level, line_dash="dot", line_color="#9e9e9e", line_width=1.5,
                annotation_text=alt_label,
                annotation_position="bottom right",
                annotation_font=dict(size=9, color="#9e9e9e"),
                row=1, col=1,
            )

    # ─── 7. 成交量 ──────────────────────────────────────────────

    # Vectorized vol colors: red for up, green for down
    vol_colors = np.where(df["close"].values >= df["open"].values, "#d32f2f", "#1b5e20").tolist()

    # Event marker colors via dict lookup
    event_color_map = {"SC": "#ff1744", "BC": "#ff1744", "SOS": "#2196f3", "SPRING": "#4caf50", "UTAD": "#ff9800"}
    event_dates = {e.date: event_color_map[e.type] for e in output.events if e.type in event_color_map}

    if event_dates:
        date_strs = df["trade_date"].dt.strftime("%Y-%m-%d")
        marker_colors = [event_dates.get(ds, vc) for ds, vc in zip(date_strs, vol_colors)]
    else:
        marker_colors = vol_colors

    fig.add_trace(go.Bar(
        x=df["idx"],
        y=df["vol"],
        marker_color=marker_colors,
        customdata=df["date_str"],
        hovertemplate="%{customdata}<br>Vol: %{y:,.0f}<extra></extra>",
        name="Volume",
        showlegend=False,
    ), row=2, col=1)

    if len(df) >= 20:
        vol_ma = df["vol"].rolling(20).mean()
        fig.add_trace(go.Scatter(
            x=df["idx"],
            y=vol_ma,
            line=dict(color="#ff9800", width=1),
            name="Vol MA20",
            showlegend=False,
        ), row=2, col=1)

    # ─── 布局 ───────────────────────────────────────────────────

    title = output.ts_code
    if output.market_environment:
        env_icons = {"trending": "📈", "trading_range": "↔️", "volatile_noisy": "🌊"}
        title += f"  {env_icons.get(output.market_environment.environment, '')}"
    if phase:
        title += f"  |  {phase.current}"
        if phase.structure_type:
            from engine.types import MarketStructure
            struct_labels = {
                MarketStructure.TRUE_ACCUMULATION.value: "True Acc",
                MarketStructure.RE_ACCUMULATION.value: "Re-Acc",
                MarketStructure.DISTRIBUTION.value: "Dist",
                MarketStructure.RE_DISTRIBUTION.value: "Re-Dist",
                MarketStructure.TREND_PULLBACK.value: "Pullback",
                MarketStructure.TREND_CONTINUATION_CONSOLIDATION.value: "Trend Cont",
                MarketStructure.NON_WYCKOFF_RANGE.value: "Non-Wyckoff",
            }
            title += f" ({struct_labels.get(phase.structure_type, phase.structure_type)})"
        if phase.wyckoff_phase:
            title += f" [Phase {phase.wyckoff_phase}]"
        title += f"  |  {phase.confidence:.0%}"

    # Three-axis confidence annotation
    if phase and phase.confidence_axes:
        ca = phase.confidence_axes
        bias_dir = "Bull" if ca.directional_bias > 0.1 else ("Bear" if ca.directional_bias < -0.1 else "Flat")
        fig.add_annotation(
            x=0.01, y=0.98,
            xref="paper", yref="paper",
            text=f"Clarity: {ca.structure_clarity:.0%} | Direction: {bias_dir} ({ca.directional_bias:+.2f}) | Validity: {ca.wyckoff_validity:.0%}",
            showarrow=False,
            font=dict(size=10, color="#9e9e9e"),
            bgcolor="rgba(0,0,0,0.5)",
            bordercolor="#555",
            borderwidth=1,
            row=1, col=1,
        )

    # ─── 9. LLM Reasoning Overlay ─────────────────────────────────

    if output.llm_reasoning and output.llm_reasoning.primary_scenario:
        llm = output.llm_reasoning
        fig.add_annotation(
            x=0.99, y=0.98,
            xref="paper", yref="paper",
            text=f"AI: {llm.primary_scenario} ({llm.primary_confidence:.0%})<br>Action: {llm.suggested_action}",
            showarrow=False,
            font=dict(size=10, color="#bbdefb"),
            bgcolor="rgba(33,33,33,0.85)",
            bordercolor="#2196f3",
            borderwidth=1,
            align="right",
        )

    # ─── 10. Conflict Warnings ────────────────────────────────────

    if phase and phase.conflicts:
        for c in phase.conflicts:
            if c.severity == "high":
                fig.add_annotation(
                    x=0.5, y=0.02,
                    xref="paper", yref="paper",
                    text=f"⚠ {c.description}",
                    showarrow=False,
                    font=dict(size=10, color="#ff1744"),
                    bgcolor="rgba(0,0,0,0.7)",
                    bordercolor="#ff1744",
                    borderwidth=1,
                )

    padding = price_range * 0.08

    fig.update_layout(
        height=800,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=50, r=50, t=60, b=30),
        title=dict(text=title, font=dict(size=16)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # X-axis: category mode with real date tick labels (no date gaps)
    display_start = max(0, n - 180)
    display_end = n - 1
    fig.update_xaxes(
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        type="linear",
        range=[display_start - 0.5, display_end + 0.5],
        row=1, col=1,
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        type="linear",
        range=[display_start - 0.5, display_end + 0.5],
        row=2, col=1,
    )

    fig.update_yaxes(
        range=[price_min - padding, price_max + padding],
        rangemode="normal",
        row=1, col=1,
    )

    return fig
