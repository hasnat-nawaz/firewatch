"""
Request and response shapes for every API endpoint (Pydantic validates all input automatically).
"""
from datetime import date as Date

from pydantic import BaseModel, Field, model_validator


class RiskRequest(BaseModel):
    cell_id: str | None = Field(None, examples=["686_1461"], description="block id, or give lat/lon")
    lat: float | None = Field(None, ge=33.4, lt=35.3)
    lon: float | None = Field(None, ge=71.8, lt=73.8)
    date: Date | None = Field(None, description="defaults to the latest day available")
    features: dict[str, float | None] | None = Field(None, description="raw feature values instead of a block")

    # Exactly one way of saying what to score: a block (id or lat/lon) or a feature dict.
    @model_validator(mode="after")
    def one_input(self):
        has_block = self.cell_id is not None or (self.lat is not None and self.lon is not None)
        if has_block == (self.features is not None):
            raise ValueError("give either cell_id / lat+lon (with optional date) or features, not both")
        return self


class RiskResponse(BaseModel):
    cell_id: str | None
    date: Date | None
    risk_score: float
    risk_level: str
    alert: bool
    frp_if_fire_mw: float
    expected_frp_mw: float
    matching_rules: list[dict] = []


class IntensityRequest(BaseModel):
    features: dict[str, float | None]


class IntensityResponse(BaseModel):
    frp_if_fire_mw: float
    risk_score: float
    expected_frp_mw: float


class PatrolRequest(BaseModel):
    date: Date | None = None
    n_drones: int = Field(10, ge=1, le=100)
    base_lat: float | None = Field(None, ge=30, le=38)
    base_lon: float | None = Field(None, ge=68, le=78)
    range_km: float | None = Field(None, gt=0, le=500)


class PatrolBlock(BaseModel):
    rank: int
    cell_id: str
    lat: float
    lon: float
    risk_score: float
    expected_frp_mw: float
    priority: float
    zone: int
    visit_order: int


class PatrolResponse(BaseModel):
    date: Date
    n_zones: int
    blocks: list[PatrolBlock]
