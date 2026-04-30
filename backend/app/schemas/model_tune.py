from pydantic import BaseModel
from .backtest import BacktestMetrics


class ModelTuneVariant(BaseModel):
    components: int
    metrics: BacktestMetrics
    equity_curve: list[float]
    buy_and_hold_curve: list[float]


class ModelTuneResponse(BaseModel):
    asset: str
    history_length: int
    variants: list[ModelTuneVariant]
