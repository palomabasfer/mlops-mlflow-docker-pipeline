"""HTTP layer: a thin FastAPI wrapper around `AppService`."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import load_config
from .service import AppError, AppService

STATIC = Path(__file__).parent / "static"
REPOSITORY = "https://github.com/palomabasfer/mlops-mlflow-docker-pipeline"


class ForecastRequest(BaseModel):
    day: str = "2012-07-16"
    weather: int = 1
    temperature: float = 24.0
    humidity: float = 55.0
    wind: float = 12.0
    holiday: bool = False


def create_app(root: Path | str, config_path: Path | str | None = None, factory=None) -> FastAPI:
    root = Path(root).resolve()
    config = load_config(config_path or root / "configs" / "pipeline.yaml")
    service = AppService(config, root, factory)
    app = FastAPI(title="DemandOps", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")

    @app.middleware("http")
    async def revalidate_assets(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(AppError)
    async def bad_request(_, error: AppError):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/health")
    def health():
        return {"status": "ok", **service.model_info()}

    @app.get("/api/meta")
    def meta():
        return {"repository": REPOSITORY}

    @app.get("/api/results")
    def results():
        return service.results()

    @app.post("/api/predict")
    def predict(request: ForecastRequest):
        return service.forecast(
            request.day, request.weather, request.temperature, request.humidity, request.wind, request.holiday
        )

    @app.post("/api/reload")
    def reload():
        return service.reload()

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app
