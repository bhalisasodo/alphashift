from __future__ import annotations

import numpy as np
import pandas as pd
from ..models.hmm import HMMModel
from .data import DataService
from .features import FeatureService
from .signals import generate_signal
from .transition import TransitionService


class RegimeService:
    def __init__(self) -> None:
        self.data_service = DataService()
        self.feature_service = FeatureService()
        self.transition_service = TransitionService()
        self.hmm_model = HMMModel()
        self._train_baseline_model()

    def _train_baseline_model(self) -> None:
        df = self.data_service.load_asset_data("BTCUSDT")
        features = self.feature_service.compute_features(df)
        scaled_features = self.feature_service.scale_features(features)
        X = scaled_features[
            [
                "log_return",
                "return_5",
                "return_10",
                "volatility",
                "volatility_z",
                "momentum",
                "trend_strength",
                "ma_diff",
                "macd",
                "macd_signal",
                "macd_hist",
                "atr",
                "obv",
                "trend_slope",
                "rsi",
                "volume_z",
            ]
        ].values
        self.hmm_model.fit(X)

    def get_pulse(self, asset: str) -> dict:
        df = self.data_service.load_asset_data(asset)
        features = self.feature_service.compute_features(df)
        scaled_features = self.feature_service.scale_features(features)
        X_full = scaled_features[
            [
                "log_return",
                "return_5",
                "return_10",
                "volatility",
                "volatility_z",
                "momentum",
                "trend_strength",
                "ma_diff",
                "macd",
                "macd_signal",
                "macd_hist",
                "atr",
                "obv",
                "trend_slope",
                "rsi",
                "volume_z",
            ]
        ].values
        self.hmm_model.fit(X_full)
        X = scaled_features[["log_return", "volatility", "momentum", "trend_strength", "volume_z", "rsi", "ma_diff"]].iloc[-20:].values
        observation = X[-1:].reshape(1, -1)
        state_index = int(self.hmm_model.predict(observation)[0])
        state_probs = self.hmm_model.get_state_probabilities(observation)[0]
        confidence = float(np.max(state_probs))
        mapped_state = self.hmm_model.map_state(state_index)
        transition_probability = self.transition_service.predict_transition_risk(confidence)
        return {
            "asset": asset.upper(),
            "state": mapped_state,
            "confidence": confidence,
            "transition_probability": float(transition_probability),
            "signal": generate_signal(mapped_state, confidence),
        }
