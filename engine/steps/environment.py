"""Step 1b: Classify Market Environment.

Determines whether the market is trending, range-bound, or volatile/noisy
BEFORE any Wyckoff classification. This is the gatekeeper — Wyckoff analysis
only applies in confirmed trading range environments.

Uses ADX(14), ATR ratio, SMA60 oscillation, and trend consistency.
"""

import numpy as np
import pandas as pd

from engine.types import MarketEnvironment, MarketEnvironmentResult, TrendResult


def classify_environment(df: pd.DataFrame, trend: TrendResult) -> MarketEnvironmentResult:
    """Classify market environment from OHLCV data.

    Uses hierarchical regime analysis: short-term (20 bar), intermediate (60 bar),
    and higher-timeframe (full data) to avoid overreacting to local momentum.
    """
    if df.empty or len(df) < 60:
        return MarketEnvironmentResult(
            environment=MarketEnvironment.VOLATILE_NOISY.value,
            reasoning="insufficient_data",
        )

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values

    # ─── ADX(14) ────────────────────────────────────────────────
    adx = _compute_adx(high, low, close, period=14)

    # ─── ATR ratio: current ATR(20) / ATR(60) ──────────────────
    atr_ratio = _compute_atr_ratio(high, low, close)

    # ─── Price oscillation: SMA60 cross count ───────────────────
    sma60 = pd.Series(close).rolling(60).mean().values
    lookback = min(60, len(close) - 1)
    oscillation = _count_sma_crosses(close[-lookback - 1:], sma60[-lookback - 1:])

    # ─── Trend consistency: % bars on same side of SMA60 ────────
    consistency = _trend_consistency(close[-lookback:], sma60[-lookback:])

    # ─── Hierarchical regime: 3 timeframes ──────────────────────
    short = _compute_regime_at_lookback(close, sma60, 20)
    intermediate = _compute_regime_at_lookback(close, sma60, 60)
    higher_tf = _compute_regime_at_lookback(close, sma60, len(close))
    regime = _synthesize_regime(short, intermediate, higher_tf)

    # ─── Classification (priority order) ────────────────────────

    # TRENDING: high ADX inherently means trending — don't over-gate on consistency
    # ADX > 40: always trending (strong directional move, consistency irrelevant)
    if adx > 40:
        return MarketEnvironmentResult(
            environment=MarketEnvironment.TRENDING.value,
            adx_14=round(adx, 2),
            atr_ratio=round(atr_ratio, 2),
            price_oscillation=oscillation,
            trend_consistency=round(consistency, 2),
            reasoning=f"ADX={adx:.1f}>40 (strong directional move)",
            regime_detail=regime,
        )
    # ADX 30-40: trending if consistency supports it
    if adx > 30 and consistency >= 0.50:
        return MarketEnvironmentResult(
            environment=MarketEnvironment.TRENDING.value,
            adx_14=round(adx, 2),
            atr_ratio=round(atr_ratio, 2),
            price_oscillation=oscillation,
            trend_consistency=round(consistency, 2),
            reasoning=f"ADX={adx:.1f}>30, consistency={consistency:.2f}>=0.50",
            regime_detail=regime,
        )
    # Moderate trending: ADX 25-30 with strong trend strength
    if (adx > 25
            and consistency > 0.60
            and trend.strength in ("strong", "moderate")):
        return MarketEnvironmentResult(
            environment=MarketEnvironment.TRENDING.value,
            adx_14=round(adx, 2),
            atr_ratio=round(atr_ratio, 2),
            price_oscillation=oscillation,
            trend_consistency=round(consistency, 2),
            reasoning=f"ADX={adx:.1f}>25, consistency={consistency:.2f}>0.60, strength={trend.strength}",
            regime_detail=regime,
        )
    # Moderate ADX 25-30: trending if consistency shows direction
    if adx > 25 and consistency >= 0.50 and trend.direction in ("uptrend", "downtrend"):
        return MarketEnvironmentResult(
            environment=MarketEnvironment.TRENDING.value,
            adx_14=round(adx, 2),
            atr_ratio=round(atr_ratio, 2),
            price_oscillation=oscillation,
            trend_consistency=round(consistency, 2),
            reasoning=f"ADX={adx:.1f}>25, consistency={consistency:.2f}>=0.50, direction={trend.direction}",
            regime_detail=regime,
        )
    # High consistency + strong trend = trending even if ADX < 25
    # Low oscillation + high consistency means price never crossed SMA60 = strong trend
    if consistency >= 0.80 and trend.strength == "strong":
        return MarketEnvironmentResult(
            environment=MarketEnvironment.TRENDING.value,
            adx_14=round(adx, 2),
            atr_ratio=round(atr_ratio, 2),
            price_oscillation=oscillation,
            trend_consistency=round(consistency, 2),
            reasoning=f"consistency={consistency:.2f}>=0.80, strength=strong (price firmly on one side of SMA60)",
            regime_detail=regime,
        )

    # TRADING_RANGE: sideways, contained volatility
    # Lower ADX threshold when higher_tf suggests consolidation
    adx_threshold = 22 if regime.get("higher_timeframe") == "consolidation" else 25
    if (adx < adx_threshold
            and oscillation >= 2
            and atr_ratio < 2.0):
        return MarketEnvironmentResult(
            environment=MarketEnvironment.TRADING_RANGE.value,
            adx_14=round(adx, 2),
            atr_ratio=round(atr_ratio, 2),
            price_oscillation=oscillation,
            trend_consistency=round(consistency, 2),
            reasoning=f"ADX={adx:.1f}<{adx_threshold}, oscillation={oscillation}>2, ATR_ratio={atr_ratio:.2f}<2.0",
            regime_detail=regime,
        )

    # VOLATILE_NOISY: everything else
    reason_parts = []
    if adx >= (22 if regime.get("higher_timeframe") == "consolidation" else 25):
        reason_parts.append(f"ADX={adx:.1f}>={adx_threshold}")
    if oscillation < 2:
        reason_parts.append(f"oscillation={oscillation}<2")
    if atr_ratio >= 2.0:
        reason_parts.append(f"ATR_ratio={atr_ratio:.2f}>=2.0")

    return MarketEnvironmentResult(
        environment=MarketEnvironment.VOLATILE_NOISY.value,
        adx_14=round(adx, 2),
        atr_ratio=round(atr_ratio, 2),
        price_oscillation=oscillation,
        trend_consistency=round(consistency, 2),
        reasoning=", ".join(reason_parts) if reason_parts else "default",
        regime_detail=regime,
    )


# ─── Helpers ─────────────────────────────────────────────────────


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Compute True Range."""
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ),
    )
    return np.concatenate([[high[0] - low[0]], tr])


def _compute_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    """Compute ADX(14) from OHLCV arrays.

    Simplified ADX: uses Wilder's smoothing for +DI/-DI then averages DX.
    """
    n = len(close)
    if n < period + 1:
        return 0.0

    tr = _true_range(high, low, close)

    # Directional movement (length n-1)
    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # Align TR with DM arrays (skip first element) then Wilder smooth
    atr_smooth = _wilder_smooth(tr[1:], period)
    plus_di = _wilder_smooth(plus_dm, period)
    minus_di = _wilder_smooth(minus_dm, period)

    # Avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di_pct = np.where(atr_smooth > 0, 100 * plus_di / atr_smooth, 0.0)
        minus_di_pct = np.where(atr_smooth > 0, 100 * minus_di / atr_smooth, 0.0)
        dx = np.where(
            (plus_di_pct + minus_di_pct) > 0,
            100 * np.abs(plus_di_pct - minus_di_pct) / (plus_di_pct + minus_di_pct),
            0.0,
        )

    if len(dx) < period:
        return 0.0

    adx = float(np.mean(dx[-period:]))
    return adx


def _wilder_smooth(data: np.ndarray, period: int) -> np.ndarray:
    """Wilder's smoothing (exponential with alpha=1/period)."""
    result = np.empty_like(data, dtype=float)
    result[0] = data[0]
    alpha = 1.0 / period
    for i in range(1, len(data)):
        result[i] = result[i - 1] * (1 - alpha) + data[i] * alpha
    return result


def _compute_atr_ratio(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """ATR(20) / ATR(60) ratio. Rising ratio = expanding volatility."""
    tr = _true_range(high, low, close)
    if len(tr) < 60:
        return 1.0

    atr_20 = float(np.mean(tr[-20:]))
    atr_60 = float(np.mean(tr[-60:]))

    if atr_60 <= 0:
        return 1.0
    return atr_20 / atr_60


def _count_sma_crosses(close: np.ndarray, sma: np.ndarray) -> int:
    """Count how many times price crosses SMA60."""
    valid = ~(np.isnan(sma) | np.isnan(close))
    if valid.sum() < 2:
        return 0

    c = close[valid]
    s = sma[valid]
    above = c > s
    crossings = 0
    for i in range(1, len(above)):
        if above[i] != above[i - 1]:
            crossings += 1
    return crossings


def _trend_consistency(close: np.ndarray, sma: np.ndarray) -> float:
    """Percentage of bars where price is on the same side of SMA60."""
    valid = ~(np.isnan(sma) | np.isnan(close))
    if valid.sum() == 0:
        return 0.0

    c = close[valid]
    s = sma[valid]
    above_count = np.sum(c > s)
    below_count = np.sum(c < s)
    total = len(c)
    return max(above_count, below_count) / total if total > 0 else 0.0


def _compute_regime_at_lookback(
    close: np.ndarray, sma60: np.ndarray, lookback: int,
) -> dict:
    """Compute regime signals at a specific lookback window."""
    lookback = min(lookback, len(close) - 1)
    if lookback < 20:
        return {"direction": "neutral", "consistency": 0.0, "oscillation": 0}

    cl = close[-lookback:]
    sm = sma60[-lookback:]

    valid = ~np.isnan(sm)
    if valid.sum() < 10:
        return {"direction": "neutral", "consistency": 0.0, "oscillation": 0}

    c = cl[valid]
    s = sm[valid]

    # Direction from net price change + SMA position
    price_change = c[-1] - c[0]
    if price_change > 0 and c[-1] > np.mean(s):
        direction = "bullish"
    elif price_change < 0 and c[-1] < np.mean(s):
        direction = "bearish"
    else:
        direction = "neutral"

    # Consistency: dominant side of SMA
    above_count = int(np.sum(c > s))
    consistency = max(above_count, len(c) - above_count) / len(c)

    # Oscillation: SMA crosses
    oscillation = _count_sma_crosses(c, s)

    return {
        "direction": direction,
        "consistency": round(consistency, 2),
        "oscillation": oscillation,
    }


def _synthesize_regime(short: dict, intermediate: dict, higher_tf: dict) -> dict:
    """Combine 3 timeframe regimes into a final regime assessment.

    Higher timeframe carries the most weight for directional classification.
    Short-term provides color for the narrative.
    """
    directions = [short["direction"], intermediate["direction"], higher_tf["direction"]]

    # Directional consensus
    bullish_count = directions.count("bullish")
    bearish_count = directions.count("bearish")

    if bullish_count >= 2:
        broad = "bullish"
    elif bearish_count >= 2:
        broad = "bearish"
    else:
        broad = "neutral"

    # Intermediate determines the regime type
    if intermediate["direction"] == "neutral" and intermediate["oscillation"] > 2:
        intermediate_regime = "consolidation"
    elif intermediate["consistency"] > 0.65:
        intermediate_regime = "trending"
    else:
        intermediate_regime = "transitional"

    # Short-term provides the local behavior label
    if short["direction"] == "bearish" and broad != "bearish":
        local = "pullback"
    elif short["direction"] == "bullish" and broad != "bullish":
        local = "bounce"
    elif short["direction"] == broad:
        local = "aligned"
    else:
        local = "mixed"

    return {
        "short_term": short,
        "intermediate": intermediate,
        "higher_timeframe": higher_tf,
        "broad_direction": broad,
        "intermediate_regime": intermediate_regime,
        "local_behavior": local,
    }
