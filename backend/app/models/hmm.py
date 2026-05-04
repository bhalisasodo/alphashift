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

    def fit_best(self, X: np.ndarray, min_components: int = 2, max_components: int | None = None) -> None:
        if X.shape[0] < 2:
            raise ValueError("Insufficient training data for HMM fit.")

        max_components = max_components if max_components is not None else self.model.n_components
        max_components = min(max_components, max(1, X.shape[0] // 3))
        max_components = max(min_components, max_components)

        best_model = None
        best_bic = np.inf

        for n in range(min_components, max_components + 1):
            model = GaussianHMM(
                n_components=n,
                covariance_type=self.model.covariance_type,
                random_state=self.model.random_state,
                n_iter=self.model.n_iter,
                tol=self.model.tol,
                verbose=False,
            )
            try:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    model.fit(X)
                bic = self._bic_for_model(model, X)
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
            except Exception:
                continue

        if best_model is not None:
            self.model = best_model
            self.is_trained = True
        else:
            self.fit(X)

    def _bic_for_model(self, model: GaussianHMM, X: np.ndarray) -> float:
        n_samples, n_features = X.shape
        log_likelihood = model.score(X)
        n_components = model.n_components

        if model.covariance_type == "diag":
            cov_params = n_components * n_features
        else:
            cov_params = n_components * n_features * (n_features + 1) / 2

        trans_params = n_components * (n_components - 1)
        start_params = n_components - 1
        mean_params = n_components * n_features
        n_params = trans_params + start_params + mean_params + cov_params

        return -2.0 * log_likelihood + n_params * np.log(n_samples)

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
        if not self.is_trained:
            raise RuntimeError("HMM model has not been trained yet.")

        if self.model.n_components <= 1:
            return "neutral"

        means = self.model.means_[:, feature_index]
        ordered = np.argsort(means)
        mapping = {
            ordered[-1]: "bullish_expansion",
            ordered[0]: "bearish_turbulence",
        }
        for idx in ordered[1:-1]:
            mapping[idx] = "stable_consolidation"
        return mapping.get(state_index, "neutral")
