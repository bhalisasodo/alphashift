from pydantic import BaseModel


class BacktestMetrics(BaseModel):
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    buy_and_hold_return: float


class BacktestResponse(BaseModel):
    asset: str
    history_length: int
    metrics: BacktestMetrics
    signals: list[str]
    equity_curve: list[float]
    buy_and_hold_curve: list[float]
