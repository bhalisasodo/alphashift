from fastapi import APIRouter, HTTPException
from ..schemas.response import PulseResponse, PriceResponse
from ..schemas.backtest import BacktestResponse
from ..schemas.model_tune import ModelTuneResponse
from ..services.regime import RegimeService
from ..services.backtest import BacktestService
from ..services.data import DataService
from ..services.features import FeatureService
from ..services.model_tune import ModelTuneService

router = APIRouter()
service = RegimeService()
backtest_service = BacktestService(DataService(), FeatureService())
model_tune_service = ModelTuneService()


@router.get("/price/{asset}", response_model=PriceResponse, summary="Get recent live price history for an asset")
async def get_price(asset: str, limit: int = 120) -> PriceResponse:
    try:
        df = DataService.load_asset_data(asset, limit=limit)
        closes = df["close"].tolist()
        timestamps = [ts.isoformat() for ts in df.index.to_pydatetime()]
        latest = closes[-1] if closes else 0.0
        change_pct = 0.0
        if len(closes) > 1:
            prev = closes[-2]
            change_pct = ((latest - prev) / prev) * 100 if prev else 0.0
        return PriceResponse(
            asset=asset.upper(),
            latest_price=latest,
            change_pct=change_pct,
            timestamps=timestamps,
            closes=closes,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/pulse/{asset}", response_model=PulseResponse, summary="Get current pulse for an asset")
async def get_pulse(asset: str) -> PulseResponse:
    try:
        return service.get_pulse(asset)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/backtest/{asset}", response_model=BacktestResponse, summary="Run backtest for an asset")
async def get_backtest(
    asset: str,
    components: int = 3,
    limit: int = 40,
    min_train_size: int = 20,
) -> BacktestResponse:
    try:
        return backtest_service.run_backtest(
            asset,
            components=components,
            limit=limit,
            min_train_size=min_train_size,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/model/tune/{asset}", response_model=ModelTuneResponse, summary="Compare different HMM component configurations")
async def get_model_tune(
    asset: str,
    component_sizes: str = "2,3,4",
    limit: int = 40,
    min_train_size: int = 20,
) -> ModelTuneResponse:
    try:
        sizes = [int(value.strip()) for value in component_sizes.split(",") if value.strip().isdigit()]
        if not sizes:
            sizes = [2, 3, 4]
        return model_tune_service.run_variants(
            asset,
            sizes,
            min_train_size=min_train_size,
            limit=limit,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
