from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureService:
    @staticmethod
    def compute_features(df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df["close"]

        features["log_return"] = np.log(close / close.shift(1)).fillna(0.0)
        features["volatility"] = features["log_return"].rolling(window=10, min_periods=1).std().fillna(0.0)
        features["momentum"] = close.pct_change(periods=5).fillna(0.0)
        features["trend_strength"] = (
            close.rolling(window=20, min_periods=1).mean() - close.rolling(window=50, min_periods=1).mean()
        ).fillna(0.0)

        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=14, min_periods=1).mean()
        avg_loss = loss.rolling(window=14, min_periods=1).mean().replace(0, 1)
        rs = avg_gain / avg_loss
        features["rsi"] = 100.0 - (100.0 / (1.0 + rs))

        features["volume_z"] = (df["volume"] - df["volume"].rolling(window=20, min_periods=1).mean()) / (
            df["volume"].rolling(window=20, min_periods=1).std().replace(0, 1)
        )
        features["volume_z"] = features["volume_z"].fillna(0.0)
        features["ma_diff"] = (
            close.rolling(window=10, min_periods=1).mean() - close.rolling(window=50, min_periods=1).mean()
        ).fillna(0.0)

        features = features.fillna(0.0)
        return features

    @staticmethod
    def scale_features(features: pd.DataFrame) -> pd.DataFrame:
        scaled = (features - features.mean()) / features.std().replace(0, 1)
        return scaled.fillna(0.0)

    @staticmethod
    def scale_window(train_X: np.ndarray, test_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(train_X, axis=0)
        std = np.std(train_X, axis=0)
        std[std == 0] = 1.0
        return (train_X - mean) / std, (test_X - mean) / std
