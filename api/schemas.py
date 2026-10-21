"""Request / response schemas for the Toll Flow Peru API."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    toll: str = Field(..., description="Toll plant name or code", examples=["Camaná"])
    year: int = Field(..., ge=2015, le=2030, examples=[2026])
    month: int = Field(..., ge=1, le=12, examples=[6])


class PathPoint(BaseModel):
    period: str
    flow: int
    lower: int
    upper: int


class PredictResponse(BaseModel):
    toll_code: str
    toll_name: str
    department: str
    operator: str
    period: str
    type: Literal["forecast", "backtest"]
    horizon_months: int
    predicted_flow: int
    lower: int
    upper: int
    actual_flow: Optional[int] = None
    same_month_last_year: Optional[int] = None
    last_observed_flow: int
    last_observed_period: str
    forecast_path: list[PathPoint]
    model_input: dict[str, Any]
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str] = None
    uptime_seconds: float
    timestamp: str
