from __future__ import annotations


def generate_signal(state: str, confidence: float) -> str:
    state = state.lower()

    if state in {"bullish", "bullish_expansion", "expansion"}:
        if confidence > 0.65:
            return "strong_long"
        if confidence > 0.45:
            return "long"

    if state in {"bearish", "bearish_turbulence", "contraction"}:
        if confidence > 0.65:
            return "reduce_exposure"
        if confidence > 0.45:
            return "hold"

    if state in {"stable_consolidation", "neutral"} and confidence > 0.70:
        return "long"

    return "hold"
