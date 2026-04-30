from __future__ import annotations

import contextlib
import io
import warnings
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.exceptions import ConvergenceWarning


class HMMModel:
    def __init__(self, n_components: int = 3, covariance_type: str = "full", random_state: int = 42):
        self.model = GaussianHMM(
            n_components=n_components,
            covariance_type=covariance_type,
            random_state=random_state,
            n_iter=200,
            tol=1e-4,
            verbose=False,
        )
        self.is_trained = False

    def fit(self, X: np.ndarray) -> None:
        if X.shape[0] < self.model.n_components:
            self.model.n_components = max(1, X.shape[0] // 2)

        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                self.model.fit(X)
            self.is_trained = True
        except Exception:
            self.model = GaussianHMM(
                n_components=self.model.n_components,
                covariance_type="diag",
                random_state=self.model.random_state,
                n_iter=self.model.n_iter,
                tol=self.model.tol,
                verbose=False,
            )
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                self.model.fit(X)
            self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("HMM model has not been trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError("HMM model has not been trained yet.")
        return self.model.predict_proba(X)

    def get_state_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)

    def map_state(self, state_index: int, feature_index: int = 0) -> str:
        means = self.model.means_[:, feature_index]
        ordered = np.argsort(means)
        mapping = {
            ordered[-1]: "bullish_expansion",
            ordered[0]: "bearish_turbulence",
        }
        for idx in ordered[1:-1]:
            mapping[idx] = "stable_consolidation"
        return mapping.get(state_index, "neutral")
