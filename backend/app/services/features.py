from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureService:
    @staticmethod
    def compute_features(df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df["volume"]

        features["log_return"] = np.log(close / close.shift(1)).fillna(0.0)
        features["return_5"] = close.pct_change(periods=5).fillna(0.0)
        features["return_10"] = close.pct_change(periods=10).fillna(0.0)
        features["volatility"] = features["log_return"].rolling(window=10, min_periods=1).std().fillna(0.0)
        features["volatility_z"] = FeatureService._zscore(features["volatility"], window=20)
        features["momentum"] = close.pct_change(periods=5).fillna(0.0)
        features["trend_strength"] = close.rolling(window=20, min_periods=1).mean() - close.rolling(window=50, min_periods=1).mean()
        features["ma_diff"] = close.rolling(window=10, min_periods=1).mean() - close.rolling(window=50, min_periods=1).mean()

        features["ema_short"] = close.ewm(span=12, adjust=False).mean()
        features["ema_long"] = close.ewm(span=26, adjust=False).mean()
        features["macd"] = features["ema_short"] - features["ema_long"]
        features["macd_signal"] = features["macd"].ewm(span=9, adjust=False).mean()
        features["macd_hist"] = features["macd"] - features["macd_signal"]

        features["atr"] = FeatureService._compute_atr(high, low, close)
        features["obv"] = FeatureService._compute_obv(close, volume)
        features["trend_slope"] = FeatureService._rolling_slope(close, window=14)

        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=14, min_periods=1).mean()
        avg_loss = loss.rolling(window=14, min_periods=1).mean().replace(0, 1)
        rs = avg_gain / avg_loss
        features["rsi"] = 100.0 - (100.0 / (1.0 + rs))

        features["volume_z"] = (volume - volume.rolling(window=20, min_periods=1).mean()) / (
            volume.rolling(window=20, min_periods=1).std().replace(0, 1)
        )
        features["volume_z"] = features["volume_z"].fillna(0.0)

        features = features.fillna(0.0)
        return features

    @staticmethod
    def scale_features(features: pd.DataFrame) -> pd.DataFrame:
        iqr = features.quantile(0.75) - features.quantile(0.25)
        scaled = (features - features.median()) / iqr.replace(0, 1)
        return scaled.fillna(0.0)

    @staticmethod
    def scale_window(train_X: np.ndarray, test_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(train_X, axis=0)
        std = np.std(train_X, axis=0)
        std[std == 0] = 1.0
        return (train_X - mean) / std, (test_X - mean) / std

    @staticmethod
    def _zscore(series: pd.Series, window: int) -> pd.Series:
        rolling_mean = series.rolling(window=window, min_periods=1).mean()
        rolling_std = series.rolling(window=window, min_periods=1).std().replace(0, 1)
        return ((series - rolling_mean) / rolling_std).fillna(0.0)

    @staticmethod
    def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        prev_close = close.shift(1).fillna(close)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=14, min_periods=1).mean().fillna(0.0)

    @staticmethod
    def _compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        direction = np.sign(close.diff().fillna(0.0))
        return (direction * volume).cumsum().fillna(0.0)

    @staticmethod
    def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
        def slope(values: np.ndarray) -> float:
            if len(values) < 2:
                return 0.0
            x = np.arange(len(values))
            return float(np.polyfit(x, values, 1)[0])

        return series.rolling(window=window, min_periods=1).apply(slope, raw=True).fillna(0.0)
