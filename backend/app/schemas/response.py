from pydantic import BaseModel


class PulseResponse(BaseModel):
    asset: str
    state: str
    confidence: float
    transition_probability: float
    signal: str


class PriceResponse(BaseModel):
    asset: str
    latest_price: float
    change_pct: float
    timestamps: list[str]
    closes: list[float]
