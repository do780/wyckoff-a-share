"""Step 3: Identify Wyckoff Events.

Strict methodology: PS, SC, AR, ST, SPRING, SHAKEOUT, SOS, LPS, BC, UT, UTAD, SOW, LPSY.

SC/BC require BOTH volume spike AND big candle (AND, not OR).
ST must make higher low than previous test.
SOS must close above TR midpoint.
"""

import pandas as pd

from engine.types import WyckoffEvent, TRResult, EventCandidate


def _volume_spike(vol: float, avg_vol: float, threshold: float = 2.0) -> bool:
    if avg_vol <= 0:
        return False
    return bool(vol > avg_vol * threshold)


def _volume_base(row: pd.Series, fallback: float) -> float:
    base = row.get("vol_ma20", fallback)
    if pd.isna(base) or base <= 0:
        return fallback
    return float(base)


def _row_volume_spike(row: pd.Series, fallback: float, threshold: float = 2.0) -> bool:
    return _volume_spike(float(row["vol"]), _volume_base(row, fallback), threshold)


def _volume_ratio(row: pd.Series, fallback: float) -> float:
    base = _volume_base(row, fallback)
    return float(row["vol"]) / base if base > 0 else 0.0


def identify_events(df: pd.DataFrame, tr: TRResult) -> list[WyckoffEvent]:
    """Scan for Wyckoff events within and near the TR."""
    if df.empty or not tr.found:
        return []

    events = []
    df = df.copy()
    df["vol_ma20"] = df["vol"].rolling(20).mean().shift(1)

    tr_mask = (df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)
    tr_df = df[tr_mask].copy()

    if len(tr_df) < 10:
        return []

    avg_vol = float(df["vol_ma20"].dropna().median()) if df["vol_ma20"].notna().any() else float(df["vol"].mean())
    support = tr.support
    resistance = tr.resistance
    tr_height = tr.height
    midpoint = support + tr_height * 0.5

    is_downtrend_before = tr.preceding_trend == "downtrend"

    if is_downtrend_before:
        _detect_accumulation_events(events, tr_df, df, tr, avg_vol, support, resistance, tr_height, midpoint)
    else:
        _detect_distribution_events(events, tr_df, df, tr, avg_vol, support, resistance, tr_height, midpoint)

    return events


def _detect_accumulation_events(
    events: list, tr_df: pd.DataFrame, df: pd.DataFrame,
    tr: TRResult, avg_vol: float, support: float, resistance: float,
    tr_height: float, midpoint: float,
):
    """Detect accumulation events: PS → SC → AR → ST → SPRING/SHAKEOUT → SOS → LPS."""

    # ─── PS (Preliminary Support) ──────────────────────────────
    # First bar with volume > 1.5x AND bullish candle. Signals buying appears.
    ps_candidates = tr_df.head(10)
    for _, row in ps_candidates.iterrows():
        vol_s = _row_volume_spike(row, avg_vol, 1.5)
        is_bullish = row["close"] > row["open"]
        if vol_s and is_bullish:
            events.append(WyckoffEvent(
                type="PS",
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["low"]), 2),
                volume_spike=True,
            ))
            break

    # ─── SC (Selling Climax) — STRICT: volume AND big candle ───
    sc_candidates = tr_df.head(20)
    for _, row in sc_candidates.iterrows():
        vol_s = _row_volume_spike(row, avg_vol, 1.5)
        is_big_red = (row["close"] < row["open"]) and (
            (row["open"] - row["close"]) / row["open"] > 0.015
        )
        if vol_s and is_big_red:  # AND, not OR
            events.append(WyckoffEvent(
                type="SC",
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["low"]), 2),
                volume_spike=True,
            ))
            break

    # ─── AR (Automatic Rally) ──────────────────────────────────
    if events and events[-1].type == "SC":
        sc_date = pd.to_datetime(events[-1].date)
        ar_candidates = tr_df[tr_df["trade_date"] > sc_date].head(10)
        for _, row in ar_candidates.iterrows():
            if row["close"] > row["open"] and row["close"] > support + tr_height * 0.3:
                events.append(WyckoffEvent(
                    type="AR",
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["high"]), 2),
                    volume_spike=_row_volume_spike(row, avg_vol, 1.5),
                ))
                break

    # ─── ST (Secondary Test) — must make higher low ────────────
    sc = next((e for e in events if e.type == "SC"), None)
    sc_price = sc.price if sc else support
    last_test_low = sc_price  # First test is SC itself

    st_candidates = tr_df[tr_df["low"] <= sc_price + tr_height * 0.1]
    for _, row in st_candidates.iterrows():
        if row["trade_date"].strftime("%Y-%m-%d") > (events[-1].date if events else ""):
            if row["vol"] < _volume_base(row, avg_vol) * 0.8:
                st_low = float(row["low"])
                # Higher-low requirement: ST must not make a lower low than previous test
                if st_low > last_test_low:
                    events.append(WyckoffEvent(
                        type="ST",
                        date=row["trade_date"].strftime("%Y-%m-%d"),
                        price=round(st_low, 2),
                        volume_spike=False,
                    ))
                    last_test_low = st_low
                    break
                # Even if not higher low, update tracking
                last_test_low = min(last_test_low, st_low)

    # ─── SPRING — break support then recover within 3 bars ─────
    for i in range(len(tr_df)):
        row = tr_df.iloc[i]
        if row["low"] < support * 0.98:
            future = tr_df.iloc[i + 1:i + 4]
            if not future.empty and (future["close"] > support).any():
                events.append(WyckoffEvent(
                    type="SPRING",
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["low"]), 2),
                    volume_spike=_row_volume_spike(row, avg_vol, 1.2),
                ))
                break

    # ─── SHAKEOUT — break support then recover within 1 bar ────
    # Only if no SPRING already detected
    if not any(e.type == "SPRING" for e in events):
        for i in range(len(tr_df)):
            row = tr_df.iloc[i]
            if row["low"] < support * 0.98:
                future = tr_df.iloc[i + 1:i + 2]
                if not future.empty and (future["close"] > support).any():
                    events.append(WyckoffEvent(
                        type="SHAKEOUT",
                        date=row["trade_date"].strftime("%Y-%m-%d"),
                        price=round(float(row["low"]), 2),
                        volume_spike=_row_volume_spike(row, avg_vol, 1.2),
                    ))
                    break

    # ─── SOS (Sign of Strength) — must close above midpoint ────
    post_tr = df[df["trade_date"] > tr.end].head(30)
    for _, row in post_tr.iterrows():
        if row["close"] > resistance:
            vol_s = _row_volume_spike(row, avg_vol, 1.3)
            events.append(WyckoffEvent(
                type="SOS",
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["close"]), 2),
                volume_spike=bool(vol_s),
            ))
            break

    # ─── LPS (Last Point of Support) ───────────────────────────
    if events and events[-1].type == "SOS":
        sos_date = pd.to_datetime(events[-1].date)
        lps_candidates = post_tr[post_tr["trade_date"] > sos_date].head(10)
        for _, row in lps_candidates.iterrows():
            if row["low"] >= resistance * 0.99 and row["vol"] < _volume_base(row, avg_vol):
                events.append(WyckoffEvent(
                    type="LPS",
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["low"]), 2),
                    volume_spike=False,
                ))
                break


def _detect_distribution_events(
    events: list, tr_df: pd.DataFrame, df: pd.DataFrame,
    tr: TRResult, avg_vol: float, support: float, resistance: float,
    tr_height: float, midpoint: float,
):
    """Detect distribution events: BC → UT/UTAD → SOW → LPSY."""

    # ─── BC (Buying Climax) — STRICT: volume AND big candle ────
    bc_candidates = tr_df.head(20)
    for _, row in bc_candidates.iterrows():
        vol_s = _row_volume_spike(row, avg_vol, 1.5)
        is_big_green = (row["close"] > row["open"]) and (
            (row["close"] - row["open"]) / row["open"] > 0.015
        )
        if vol_s and is_big_green:  # AND, not OR
            events.append(WyckoffEvent(
                type="BC",
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["high"]), 2),
                volume_spike=True,
            ))
            break

    # ─── UT (Upthrust) — high > resistance, close back below ───
    # Classic UT without the 1% requirement (that's UTAD)
    for i in range(len(tr_df)):
        row = tr_df.iloc[i]
        if row["high"] > resistance:
            future = tr_df.iloc[i + 1:i + 4]
            if not future.empty and (future["close"] < resistance).any():
                events.append(WyckoffEvent(
                    type="UT",
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["high"]), 2),
                    volume_spike=_row_volume_spike(row, avg_vol, 1.2),
                ))
                break

    # ─── UTAD (Upthrust After Distribution) — 1% above + reversal ──
    if not any(e.type == "UT" for e in events):
        for i in range(len(tr_df)):
            row = tr_df.iloc[i]
            if row["high"] > resistance * 1.01:
                future = tr_df.iloc[i + 1:i + 4]
                if not future.empty and (future["close"] < resistance).any():
                    events.append(WyckoffEvent(
                        type="UTAD",
                        date=row["trade_date"].strftime("%Y-%m-%d"),
                        price=round(float(row["high"]), 2),
                        volume_spike=_row_volume_spike(row, avg_vol, 1.3),
                    ))
                    break

    # ─── SOW (Sign of Weakness) ────────────────────────────────
    post_tr = df[df["trade_date"] > tr.end].head(30)
    for _, row in post_tr.iterrows():
        if row["close"] < support:
            vol_s = _row_volume_spike(row, avg_vol, 1.3)
            events.append(WyckoffEvent(
                type="SOW",
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["close"]), 2),
                volume_spike=bool(vol_s),
            ))
            break

    # ─── LPSY (Last Point of Supply) ───────────────────────────
    if events and events[-1].type == "SOW":
        sow_date = pd.to_datetime(events[-1].date)
        lpsy_candidates = post_tr[post_tr["trade_date"] > sow_date].head(10)
        for _, row in lpsy_candidates.iterrows():
            if row["high"] <= support * 1.01 and row["vol"] < _volume_base(row, avg_vol):
                events.append(WyckoffEvent(
                    type="LPSY",
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["high"]), 2),
                    volume_spike=False,
                ))
                break


def identify_event_candidates(
    df: pd.DataFrame, tr: TRResult,
) -> list[EventCandidate]:
    """Probabilistic event detection — softer rules than identify_events().

    Produces candidates with confidence scores. Runs alongside the existing
    binary detection without modifying it.
    """
    if df.empty or not tr.found:
        return []

    df = df.copy()
    df["vol_ma20"] = df["vol"].rolling(20).mean().shift(1)

    tr_mask = (df["trade_date"] >= tr.start) & (df["trade_date"] <= tr.end)
    tr_df = df[tr_mask]

    if len(tr_df) < 10:
        return []

    avg_vol = float(df["vol_ma20"].dropna().median()) if df["vol_ma20"].notna().any() else float(df["vol"].mean())
    support = tr.support
    resistance = tr.resistance

    candidates = []

    # ─── possible_SC: vol > 1.2x OR big red candle (lower bar) ───
    for _, row in tr_df.head(20).iterrows():
        vol_soft = _row_volume_spike(row, avg_vol, 1.2)
        is_big_red = (row["close"] < row["open"]) and (
            (row["open"] - row["close"]) / row["open"] > 0.01
        )
        if vol_soft or is_big_red:
            conf = 0.3
            if vol_soft and is_big_red:
                conf = 0.5
            elif vol_soft:
                conf = 0.35
            candidates.append(EventCandidate(
                type="possible_SC",
                confidence=conf,
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["low"]), 2),
                volume_spike=bool(vol_soft),
                reasoning=f"vol_ratio={_volume_ratio(row, avg_vol):.1f}x, candle_pct={abs(row['close']-row['open'])/row['open']*100:.1f}%",
            ))
            break

    # ─── possible_BC: vol > 1.2x OR big green candle ─────────────
    for _, row in tr_df.head(20).iterrows():
        vol_soft = _row_volume_spike(row, avg_vol, 1.2)
        is_big_green = (row["close"] > row["open"]) and (
            (row["close"] - row["open"]) / row["open"] > 0.01
        )
        if vol_soft or is_big_green:
            conf = 0.3
            if vol_soft and is_big_green:
                conf = 0.5
            elif vol_soft:
                conf = 0.35
            candidates.append(EventCandidate(
                type="possible_BC",
                confidence=conf,
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["high"]), 2),
                volume_spike=bool(vol_soft),
                reasoning=f"vol_ratio={_volume_ratio(row, avg_vol):.1f}x, candle_pct={abs(row['close']-row['open'])/row['open']*100:.1f}%",
            ))
            break

    # ─── possible_SPRING: break support * 0.995 (softer) ─────────
    for i in range(len(tr_df)):
        row = tr_df.iloc[i]
        if row["low"] < support * 0.995:
            future = tr_df.iloc[i + 1:i + 4]
            if not future.empty and (future["close"] > support * 0.995).any():
                candidates.append(EventCandidate(
                    type="possible_SPRING",
                    confidence=0.35,
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["low"]), 2),
                    volume_spike=_row_volume_spike(row, avg_vol, 1.1),
                    reasoning=f"break_below_support_by={abs(row['low']-support)/support*100:.1f}%, recovered within 3 bars",
                ))
                break

    # ─── possible_UTAD: high > resistance * 1.005 with reversal ──
    for i in range(len(tr_df)):
        row = tr_df.iloc[i]
        if row["high"] > resistance * 1.005:
            future = tr_df.iloc[i + 1:i + 4]
            if not future.empty and (future["close"] < resistance).any():
                candidates.append(EventCandidate(
                    type="possible_UTAD",
                    confidence=0.3,
                    date=row["trade_date"].strftime("%Y-%m-%d"),
                    price=round(float(row["high"]), 2),
                    volume_spike=_row_volume_spike(row, avg_vol, 1.1),
                    reasoning=f"break_above_resistance_by={abs(row['high']-resistance)/resistance*100:.1f}%, reversed within 3 bars",
                ))
                break

    # ─── possible_SOS: post-TR close above resistance, softer ────
    post_tr = df[df["trade_date"] > tr.end].head(30)
    for _, row in post_tr.iterrows():
        if row["close"] > resistance * 0.99:
            vol_soft = _row_volume_spike(row, avg_vol, 1.1)
            conf = 0.35 if vol_soft else 0.25
            candidates.append(EventCandidate(
                type="possible_SOS",
                confidence=conf,
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["close"]), 2),
                volume_spike=bool(vol_soft),
                reasoning=f"close={row['close']:.2f} vs resistance={resistance:.2f}",
            ))
            break

    # ─── possible_SOW: post-TR close below support, softer ───────
    for _, row in post_tr.iterrows():
        if row["close"] < support * 1.01:
            vol_soft = _row_volume_spike(row, avg_vol, 1.1)
            conf = 0.35 if vol_soft else 0.25
            candidates.append(EventCandidate(
                type="possible_SOW",
                confidence=conf,
                date=row["trade_date"].strftime("%Y-%m-%d"),
                price=round(float(row["close"]), 2),
                volume_spike=bool(vol_soft),
                reasoning=f"close={row['close']:.2f} vs support={support:.2f}",
            ))
            break

    return candidates
