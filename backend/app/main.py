from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from .api.routes import router as pulse_router

app = FastAPI(
    title="AlphaShift Pulse API",
    description="Real-time market regime intelligence service for crypto assets.",
    version="0.1.0",
)

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/dashboard", StaticFiles(directory=str(static_dir), html=True), name="dashboard")

app.include_router(pulse_router, prefix="/api")


@app.get("/", summary="Dashboard redirect")
async def dashboard_redirect() -> RedirectResponse:
    return RedirectResponse(url="/dashboard/")


@app.get("/status", summary="Service status")
async def status() -> dict:
    return {"status": "ok", "service": "alphashift pulse api"}
