from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class TransitionModel:
    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=500)
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self.is_trained = True

    def predict_probability(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("Transition model has not been trained yet.")
        return self.model.predict_proba(X)[:, 1]
