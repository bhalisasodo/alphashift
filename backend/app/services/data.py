from __future__ import annotations

import numpy as np
import pandas as pd
import requests
from pathlib import Path
from typing import Optional


class DataService:
    BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
    REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}

    @staticmethod
    def load_asset_data(
        asset: str,
        source_csv: Optional[str] = None,
        interval: str = "1d",
        limit: int = 1000,
    ) -> pd.DataFrame:
        if source_csv:
            path = Path(source_csv)
            if path.exists():
                df = DataService._read_csv(path)
                return df.iloc[-limit:] if limit is not None else df
            raise FileNotFoundError(f"Requested CSV file does not exist: {source_csv}")

        local_file = DataService._find_local_csv(asset)
        if local_file is not None:
            df = DataService._read_csv(local_file)
            return df.iloc[-limit:] if limit is not None else df

        try:
            return DataService.fetch_binance_klines(asset, interval=interval, limit=limit)
        except Exception:
            df = DataService._synthetic_data()
            return df.iloc[-limit:] if limit is not None else df

    @staticmethod
    def _find_local_csv(asset: str) -> Path | None:
        candidates = [asset, asset.upper(), asset.lower(), asset.replace("/", "")]
        data_dir = Path("data")
        for candidate in candidates:
            for suffix in ["csv", "CSV"]:
                candidate_path = data_dir / f"{candidate}.{suffix}"
                if candidate_path.exists():
                    return candidate_path
        return None

    @staticmethod
    def _read_csv(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, parse_dates=["timestamp", "date"], index_col=False)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], utc=True)
            df = df.set_index("date")
        else:
            raise ValueError("CSV file must contain either 'timestamp' or 'date' column.")

        missing = DataService.REQUIRED_COLUMNS.difference(df.columns)
        if missing:
            raise ValueError(f"CSV file is missing required columns: {sorted(missing)}")

        df = df.sort_index()
        return df[["open", "high", "low", "close", "volume"]].astype(float)

    @staticmethod
    def fetch_binance_klines(symbol: str, interval: str = "1d", limit: int = 1000) -> pd.DataFrame:
        response = requests.get(
            DataService.BINANCE_KLINES_URL,
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
            timeout=15,
        )
        response.raise_for_status()
        raw = response.json()
        if not raw:
            raise ValueError(f"Binance returned no data for {symbol}")

        columns = [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "ignore",
        ]
        df = pd.DataFrame(raw, columns=columns)
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df = df.set_index("timestamp")
        df = df[["open", "high", "low", "close", "volume"]].astype(float)
        return df

    @staticmethod
    def _synthetic_data() -> pd.DataFrame:
        n = 200
        rng = pd.date_range(end=pd.Timestamp.utcnow(), periods=n, freq="D")
        prices = 30000 + np.cumsum(np.random.normal(loc=0.2, scale=600.0, size=n))
        volume = 5e9 + np.random.normal(scale=2e8, size=n)
        return pd.DataFrame(
            {
                "close": prices,
                "open": prices - np.random.normal(loc=10.0, scale=50.0, size=n),
                "high": prices + np.random.normal(loc=20.0, scale=50.0, size=n),
                "low": prices - np.random.normal(loc=20.0, scale=50.0, size=n),
                "volume": np.abs(volume),
            },
            index=rng,
        )
