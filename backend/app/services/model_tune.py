from __future__ import annotations

from typing import List
from .backtest import BacktestService
from .data import DataService
from .features import FeatureService


class ModelTuneService:
    def __init__(self) -> None:
        self.backtest_service = BacktestService(DataService(), FeatureService())

    def run_variants(
        self,
        asset: str,
        component_sizes: List[int],
        min_train_size: int = 20,
        limit: int = 40,
    ) -> dict:
        results = []
        history_length = None
        for components in component_sizes:
            try:
                backtest = self.backtest_service.run_backtest(
                    asset,
                    components=components,
                    min_train_size=min_train_size,
                    limit=limit,
                )
                history_length = backtest["history_length"]
                results.append(
                    {
                        "components": components,
                        "metrics": backtest["metrics"],
                        "equity_curve": backtest["equity_curve"],
                        "buy_and_hold_curve": backtest["buy_and_hold_curve"],
                    }
                )
            except Exception:
                results.append(
                    {
                        "components": components,
                        "metrics": {
                            "total_return": 0.0,
                            "annualized_return": 0.0,
                            "annualized_volatility": 0.0,
                            "sharpe_ratio": 0.0,
                            "max_drawdown": 0.0,
                            "buy_and_hold_return": 0.0,
                        },
                        "equity_curve": [],
                        "buy_and_hold_curve": [],
                    }
                )

        return {
            "asset": asset.upper(),
            "history_length": history_length or 0,
            "variants": results,
        }
