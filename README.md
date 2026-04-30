# AlphaShift

AlphaShift is a real-time market regime intelligence system for cryptocurrency assets.

## Project structure

- `backend/app/main.py` - FastAPI application entrypoint
- `backend/app/api/routes.py` - API routes for pulse inference
- `backend/app/services/` - data ingestion, feature generation, regime model, signal generation
- `backend/app/models/` - HMM and transition model wrappers
- `backend/app/schemas/` - response models

## Quick start

1. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

2. Run the API locally:

```bash
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

3. Open the dashboard in your browser:

```bash
http://127.0.0.1:8000/dashboard/
```

4. Query the endpoint directly:

```bash
curl http://127.0.0.1:8000/api/pulse/BTCUSDT
```

5. Run backtesting for an asset:

```bash
curl http://127.0.0.1:8000/api/backtest/BTCUSDT
```

## Data ingestion

The service now attempts to load the asset from a local CSV in `data/{asset}.csv`, `data/{asset.upper()}.csv`, or `data/{asset.lower()}.csv` first. The CSV should include either a `timestamp` or `date` column plus `open`, `high`, `low`, `close`, and `volume`.
If no local file exists, it falls back to Binance daily klines from the public REST API.

## Backtesting

The backtest engine now performs out-of-sample rolling inference. It trains the HMM on historical data up to each day, then generates the next day signal from the trained model.

## Next work items

- Add real crypto data ingestion from exchange APIs or historical CSVs
- Add transition risk model training using exogenous covariates
- Add backtesting engine for strategy validation
- Add frontend dashboard and deployment configuration
