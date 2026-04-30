from __future__ import annotations


def generate_signal(state: str, confidence: float) -> str:
    state = state.lower()
    if state in {"bullish", "bullish_expansion", "expansion"} and confidence > 0.55:
        return "strong_long"
    if state in {"bearish", "bearish_turbulence", "contraction"} and confidence > 0.45:
        return "reduce_exposure"
    return "hold"
