from __future__ import annotations


class TransitionService:
    def predict_transition_risk(self, confidence: float) -> float:
        return float(min(max(1.0 - confidence, 0.0), 1.0))
