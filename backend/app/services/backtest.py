from __future__ import annotations

import numpy as np
import pandas as pd
from ..models.hmm import HMMModel
from .signals import generate_signal


class BacktestEngine:
    def __init__(self, initial_capital: float = 100_000.0, transaction_cost: float = 0.0) -> None:
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost

    @staticmethod
    def _signal_to_position(signal: str | float | int | None) -> float:
        if not isinstance(signal, str):
            return 0.0
        if signal == "strong_long":
            return 1.0
        if signal == "long":
            return 0.60
        if signal == "reduce_exposure":
            return 0.0
        return 0.0

    def run(self, df: pd.DataFrame, signals: pd.Series) -> dict:
        returns = df["close"].pct_change().fillna(0.0)
        positions = signals.shift(1).fillna("hold").map(self._signal_to_position).fillna(0.0)
        transaction_costs = self.transaction_cost * positions.diff().abs().fillna(positions.abs())
        strategy_returns = positions * returns - transaction_costs
        equity = (1.0 + strategy_returns).cumprod() * self.initial_capital
        buy_and_hold = (1.0 + returns).cumprod() * self.initial_capital
        metrics = self._compute_metrics(equity, strategy_returns, buy_and_hold, positions)
        return {
            "equity_curve": equity.tolist(),
            "buy_and_hold_curve": buy_and_hold.tolist(),
            "metrics": metrics,
            "signal_count": int((signals == "strong_long").sum()),
        }

    def _compute_metrics(
        self,
        equity: pd.Series,
        strategy_returns: pd.Series,
        buy_and_hold: pd.Series,
        positions: pd.Series,
    ) -> dict:
        total_return = float(equity.iloc[-1] / self.initial_capital - 1)
        period_years = len(strategy_returns) / 252.0 if len(strategy_returns) > 0 else 1.0
        annualized_return = float((equity.iloc[-1] / self.initial_capital) ** (1.0 / period_years) - 1)
        annualized_volatility = float(strategy_returns.std() * np.sqrt(252))
        sharpe_ratio = float((strategy_returns.mean() * 252.0) / (annualized_volatility or 1.0))
        peak = equity.cummax()
        drawdown = (equity - peak) / peak
        max_drawdown = float(drawdown.min())
        buy_hold_return = float(buy_and_hold.iloc[-1] / self.initial_capital - 1)
        trade_count = int(positions.diff().abs().gt(0).sum())
        active_days = int(positions.abs().gt(0).sum())
        win_rate = float(
            strategy_returns[positions.abs() > 0].gt(0).mean()
            if active_days > 0
            else 0.0
        )
        return {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "buy_and_hold_return": buy_hold_return,
            "trade_count": trade_count,
            "active_days": active_days,
            "win_rate": win_rate,
        }


class BacktestService:
    def __init__(self, data_service, feature_service) -> None:
        self.data_service = data_service
        self.feature_service = feature_service
        self.engine = BacktestEngine()

    def run_backtest(
        self,
        asset: str,
        components: int = 3,
        min_train_size: int = 20,
        limit: int = 40,
    ) -> dict:
        df = self.data_service.load_asset_data(asset, limit=limit)
        features = self.feature_service.compute_features(df)
        X = features[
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
        signals = self._build_rolling_signals(X, df.index, components, min_train_size)
        results = self.engine.run(df, signals)
        return {
            "asset": asset.upper(),
            "history_length": len(df),
            "signals": signals.tolist(),
            "equity_curve": results["equity_curve"],
            "buy_and_hold_curve": results["buy_and_hold_curve"],
            "metrics": results["metrics"],
        }

    def _build_rolling_signals(self, X: np.ndarray, index: pd.Index, components: int, min_train_size: int) -> pd.Series:
        signal_index = []
        signal_values = []
        for i in range(len(X)):
            if i < min_train_size:
                signal_index.append(index[i])
                signal_values.append("hold")
                continue

            train_X = X[:i]
            test_X = X[i].reshape(1, -1)
            scaled_train_X, scaled_test_X = self.feature_service.scale_window(train_X, test_X)
            model = HMMModel(n_components=components)
            try:
                if components > 1 and scaled_train_X.shape[0] >= 6:
                    model.fit_best(scaled_train_X, min_components=2, max_components=components)
                else:
                    model.fit(scaled_train_X)
                state_probs = model.predict_proba(scaled_test_X)[0]
                state_index = int(np.argmax(state_probs))
                mapped_state = model.map_state(state_index)
                confidence = float(np.max(state_probs))
            except Exception:
                mapped_state = "hold"
                confidence = 0.0
            signal_index.append(index[i])
            signal_values.append(generate_signal(mapped_state, confidence))

        return pd.Series(signal_values, name="signal", index=signal_index)
