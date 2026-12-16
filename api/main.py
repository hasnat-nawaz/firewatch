"""
FireWatch-PK FastAPI service: real-time wildfire risk, fire size, patrol plans, fire-file zoning,
weekly outlook and association rules. Models are loaded once at startup; the API never trains.
Run locally:  uvicorn api.main:app --reload      then open http://127.0.0.1:8000/docs
"""
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from api.model_store import ModelStore
from api.schemas import (
    IntensityRequest,
    IntensityResponse,
    PatrolBlock,
    PatrolRequest,
    PatrolResponse,
    RiskRequest,
    RiskResponse,
)
from data_pipeline import config as C
from data_pipeline.fires import clean_fires
from data_pipeline.grid import box_rows_cols, cell_index, make_cell_id, nearest_weather_point
from model_pipeline.recommend import make_zones


# One JSON object per log line (easy to search in Docker / cloud logs).
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({"time": self.formatTime(record), "level": record.levelname, "msg": record.getMessage(),
                           **getattr(record, "extra_fields", {})})


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
log = logging.getLogger("firewatch")
log.handlers, log.level, log.propagate = [handler], logging.INFO, False


# Load the production model once when the server starts.
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = ModelStore()
    log.info("model loaded", extra={"extra_fields": {"version": app.state.store.version}})
    yield


app = FastAPI(title="FireWatch-PK API", version="1.0.0", lifespan=lifespan,
              description="Wildfire risk for 5 km forest blocks in northern Pakistan "
                          "(Earth & Environmental Intelligence)")


# Log every request with its duration, and return the duration in a header.
@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    response.headers["X-Process-Time-ms"] = str(ms)
    log.info("request", extra={"extra_fields": {"method": request.method, "path": request.url.path,
                                                "status": response.status_code, "ms": ms}})
    return response


# The loaded model store.
def store() -> ModelStore:
    return app.state.store


# Serve the minimal web dashboard at the root URL.
@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# Liveness check used by Docker HEALTHCHECK and the CD smoke test.
@app.get("/health")
def health():
    return {"status": "ok", "model_version": store().version}


# Which model is live, how good it is, and which dates the API can score.
@app.get("/model-info")
def model_info():
    s = store()
    m = s.metrics
    return {"version": s.version, "classifier": m.get("classifier"), "regressor": m.get("regressor"),
            "test_metrics": m.get("classification", {}).get("test"),
            "regression_test": m.get("regression", {}).get("test"),
            "recommendation": m.get("recommendation"), "features": s.all_features,
            "dates_available": [str(s.dates[0]), str(s.dates[-1])], "n_blocks": len(s.forest_cells)}


# Fire risk for one block on one day (by cell_id or lat/lon), or for raw numeric feature values.
@app.post("/predict/risk", response_model=RiskResponse)
def predict_risk(req: RiskRequest):
    s = store()
    if req.features is not None:
        try:
            X = s.frame_from_features(req.features)
        except KeyError as e:
            raise HTTPException(422, f"missing features: {e.args[0]}") from None
        cell, day, row = None, None, req.features
    else:
        cell = req.cell_id
        if cell is None:
            r, c = cell_index([req.lat], [req.lon])
            cell = str(make_cell_id(r, c)[0])
        if cell not in s.forest_cells:
            raise HTTPException(404, f"{cell} is not a forest block in the study area")
        d = s.day(req.date)
        if d.empty:
            raise HTTPException(404, f"no features for {req.date}; available {s.dates[0]} to {s.dates[-1]}")
        rows = d[d["cell_id"] == cell]
        X, day, row = rows[s.all_features].astype(float), rows["date"].iloc[0].date(), rows.iloc[0].to_dict()
    p = float(s.risk(X)[0])
    frp = float(s.frp_if_fire(X)[0])
    return RiskResponse(cell_id=cell, date=day, risk_score=round(p, 5), risk_level=s.level(p),
                        alert=p >= s.clf["threshold"], frp_if_fire_mw=round(frp, 2),
                        expected_frp_mw=round(p * frp, 3), matching_rules=s.matching_rules(row))


# Expected fire size (MW) from numeric feature values.
@app.post("/predict/intensity", response_model=IntensityResponse)
def predict_intensity(req: IntensityRequest):
    s = store()
    try:
        X = s.frame_from_features(req.features)
    except KeyError as e:
        raise HTTPException(422, f"missing features: {e.args[0]}") from None
    p, frp = float(s.risk(X)[0]), float(s.frp_if_fire(X)[0])
    return IntensityResponse(frp_if_fire_mw=round(frp, 2), risk_score=round(p, 5), expected_frp_mw=round(p * frp, 3))


# Upload a NASA FIRMS CSV: clean it like the training data, keep forest fires, group them into DBSCAN zones.
@app.post("/zones/from-csv")
async def zones_from_csv(file: UploadFile = File(..., description="FIRMS fire CSV (archive or NRT format)")):
    try:
        raw = pd.read_csv(io.BytesIO(await file.read()))
        if "type" not in raw.columns:
            raw["type"] = 0
        fires, counts = clean_fires(raw)
    except (KeyError, ValueError, pd.errors.ParserError) as e:
        raise HTTPException(422, f"not a valid FIRMS CSV: {e}") from None
    fires = fires[fires["cell_id"].isin(store().forest_cells)].reset_index(drop=True)
    counts["in_forest_blocks"] = len(fires)
    fires["zone"] = make_zones(fires["latitude"].to_numpy(), fires["longitude"].to_numpy())
    features = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.longitude, r.latitude]},
                 "properties": {"zone": int(r.zone), "cell_id": r.cell_id, "frp": float(r.frp),
                                "local_date": str(r.local_date.date())}} for r in fires.itertuples()]
    return {"counts": counts, "n_zones": int(fires["zone"].nunique()),
            "geojson": {"type": "FeatureCollection", "features": features}}


# Great-circle distance in km.
def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


# Recommend where to send N drones on a day: top blocks by risk x expected size, zones, and a visit order.
@app.post("/recommend/patrol", response_model=PatrolResponse)
def recommend_patrol(req: PatrolRequest):
    s = store()
    d = s.day(req.date).copy()
    if d.empty:
        raise HTTPException(404, f"no features for {req.date}; available {s.dates[0]} to {s.dates[-1]}")
    X = d[s.all_features].astype(float)
    d["risk_score"] = s.risk(X)
    d["expected_frp_mw"] = d["risk_score"] * s.frp_if_fire(X)
    d["priority"] = d["expected_frp_mw"]   # risk x fire size if it happens
    has_base = req.base_lat is not None and req.base_lon is not None
    if has_base and req.range_km:
        d = d[haversine_km(req.base_lat, req.base_lon, d["lat"], d["lon"]) <= req.range_km]
    top = d.nlargest(req.n_drones, "priority").reset_index(drop=True)
    top["zone"] = make_zones(top["lat"].to_numpy(), top["lon"].to_numpy())
    # Simple nearest-neighbour route from the base (or from the highest-priority block).
    order, left = [], list(range(len(top)))
    here = (req.base_lat, req.base_lon) if has_base else (top["lat"].iloc[0], top["lon"].iloc[0]) if len(top) else None
    while left:
        nxt = min(left, key=lambda i: haversine_km(here[0], here[1], top["lat"].iloc[i], top["lon"].iloc[i]))
        order.append(nxt)
        left.remove(nxt)
        here = (top["lat"].iloc[nxt], top["lon"].iloc[nxt])
    visit = {i: n + 1 for n, i in enumerate(order)}
    blocks = [PatrolBlock(rank=i + 1, cell_id=r.cell_id, lat=round(r.lat, 4), lon=round(r.lon, 4),
                          risk_score=round(r.risk_score, 5),
                          expected_frp_mw=round(r.expected_frp_mw, 3), priority=round(r.priority, 3),
                          zone=int(r.zone), visit_order=visit[i]) for i, r in enumerate(top.itertuples())]
    day = d["date"].iloc[0].date() if len(d) else (req.date or s.dates[-1])
    return PatrolResponse(date=day, n_zones=int(top["zone"].nunique()) if len(top) else 0, blocks=blocks)


# Map layers for the dashboard: every 5 km block in the study box (forest blocks with their risk on the day,
# non-forest blocks marked as not kept) and the 25 weather cells (each block uses its nearest weather point).
@app.get("/map/blocks")
def map_blocks(date: str | None = None):
    s = store()
    d = s.day(date).copy()
    if d.empty:
        raise HTTPException(404, f"no features for {date}; available {s.dates[0]} to {s.dates[-1]}")
    X = d[s.all_features].astype(float)
    d["risk"] = s.risk(X)
    d["exp_frp"] = d["risk"] * s.frp_if_fire(X)
    wlat, wlon = nearest_weather_point(d["lat"].to_numpy(), d["lon"].to_numpy())
    wid = {(la, lo): f"W{i * len(C.WEATHER_LONS) + j + 1}"
           for i, la in enumerate(reversed(C.WEATHER_LATS)) for j, lo in enumerate(C.WEATHER_LONS)}
    d["weather_id"] = [wid[(la, lo)] for la, lo in zip(wlat, wlon, strict=True)]
    forest = d.set_index("cell_id")
    keep = ["temperature_2m_max", "relative_humidity_2m_min", "wind_gusts_10m_max", "rain_7d", "days_since_rain",
            "fires_7d", "nbr_fires_7d"]
    rows, cols = box_rows_cols()
    blocks = []
    for r in rows:
        for c in cols:
            cid = f"{r}_{c}"
            b = {"id": cid, "s": round(r * C.CELL, 4), "w": round(c * C.CELL, 4)}
            if cid in forest.index:
                f = forest.loc[cid]
                b.update(kept=True, risk=round(float(f["risk"]), 5), level=s.level(float(f["risk"])),
                         exp_frp=round(float(f["exp_frp"]), 3), block_type=int(f["block_type"]),
                         forest_pct=round(100 * float(f["forest_frac"])), weather_id=f["weather_id"],
                         weather={k: round(float(f[k]), 1) for k in keep})
            else:
                b["kept"] = False
            blocks.append(b)
    half = C.WEATHER_STEP / 2
    weather = [{"id": wid[(la, lo)], "lat": la, "lon": lo,
                "s": max(la - half, C.SOUTH), "n": min(la + half, C.NORTH),
                "w": max(lo - half, C.WEST), "e": min(lo + half, C.EAST),
                "n_blocks": int((d["weather_id"] == wid[(la, lo)]).sum())}
               for la in C.WEATHER_LATS for lo in C.WEATHER_LONS]
    return {"date": str(d["date"].iloc[0].date()), "cell_deg": C.CELL, "threshold": s.clf["threshold"],
            "box": {"west": C.WEST, "east": C.EAST, "south": C.SOUTH, "north": C.NORTH},
            "blocks": blocks, "weather_cells": weather}


# Regional outlook: total forest-fire detections expected in the next weeks (with an 80% range).
@app.get("/forecast/weekly")
def forecast_weekly(weeks: int = Query(4, ge=1, le=4)):
    return {"forecast": store().forecast[:weeks]}


# Association rules "conditions -> FIRE", strongest first.
@app.get("/rules")
def rules(min_lift: float = Query(1.0, ge=0), limit: int = Query(10, ge=1, le=50)):
    s = store()
    out = [r for r in s.rules if r["lift"] >= min_lift][:limit]
    return {"cutoffs": s.cuts, "rules": out, "note": "lift/confidence are from a fire-enriched sample; rank only"}
