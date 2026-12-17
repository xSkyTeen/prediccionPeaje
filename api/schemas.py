"""Request / response schemas for the Unsupervised Toll Flow Peru API."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    toll: str = Field(..., description="Toll plant name or code", examples=["Camaná"])
    year: int = Field(default=2026, ge=2014, le=2030, examples=[2026])
    month: int = Field(default=3, ge=1, le=12, examples=[3])
    custom_flow: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional synthetic vehicle volume override for What-If anomaly testing",
    )
    custom_heavy_pct: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional synthetic heavy commercial vehicle share (%) override",
    )


PredictRequest = AnalyzeRequest


class PeerTollPoint(BaseModel):
    code: str
    name: str
    department: str
    cluster_id: int
    cluster_name: str
    cluster_name_es: str
    color: str
    distance: float
    median_flow: int
    heavy_ratio_pct: float


class AnalyzeResponse(BaseModel):
    toll_code: str
    toll_name: str
    department: str
    operator: str
    period: str
    mode: Literal["historical", "simulation"]
    type: Literal["historical", "simulation"]
    evaluated_flow: int
    predicted_flow: int
    light_flow: int
    heavy_flow: int
    heavy_share_pct: float
    rolling_median_12m: int
    same_month_last_year: Optional[int] = None
    last_observed_flow: int
    last_observed_period: str
    is_anomaly: bool
    anomaly_status: Literal["anomaly", "watch", "normal"]
    anomaly_score: float
    primary_driver: str
    anomaly: dict[str, Any]
    cluster: dict[str, Any]
    peer_tolls: list[PeerTollPoint]
    profile_input: dict[str, Any]
    anomaly_input: dict[str, Any]
    model_input: dict[str, Any]
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str] = None
    uptime_seconds: float
    timestamp: str


class CsvPayloadRequest(BaseModel):
    csv_content: str = Field(..., description="Raw CSV string (; or , separated)")
    retrain: bool = Field(default=True, description="Whether to retrain the unsupervised models immediately")


class AppendRecordsRequest(BaseModel):
    records: Optional[list[dict[str, Any]]] = Field(
        default=None, description="List of toll records to validate and append"
    )
    simulate_next_month: bool = Field(
        default=False, description="If true, generates a full next-month batch for all active tolls"
    )
    growth_pct: float = Field(default=3.5, ge=-50.0, le=100.0, description="YoY growth % when simulating next month")
    inject_anomalies: int = Field(
        default=0, ge=0, le=20, description="Optional count of blockade shocks to inject into simulated month"
    )
    retrain: bool = Field(default=True, description="Whether to retrain unsupervised models immediately")


class ResetDatasetRequest(BaseModel):
    max_period: str = Field(default="2026-03", pattern=r"^\d{4}-\d{2}$", examples=["2026-03"])
