"""
API tests with FastAPI's TestClient: every endpoint, JSON input, numeric features, file upload and errors.
"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from data_pipeline import config as C


# Start the app once (this runs the startup hook that loads the model).
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# A block id and date that exist in the serving table.
@pytest.fixture(scope="module")
def known(client):
    s = app.state.store
    return s.serving["cell_id"].iloc[0], str(s.dates[-1])


# Root dashboard serves HTML; health and model info answer and report the model version.
def test_health_and_info(client):
    home = client.get("/")
    assert home.status_code == 200 and "FireWatch-PK" in home.text
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "X-Process-Time-ms" in r.headers
    info = client.get("/model-info").json()
    assert info["version"] and info["features"]


# Risk by cell_id, by lat/lon and by raw feature values all work and agree in format.
def test_predict_risk_modes(client, known):
    cell, day = known
    r = client.post("/predict/risk", json={"cell_id": cell, "date": day})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["risk_score"] <= 1 and body["risk_level"] in {"low", "medium", "high"}
    lat, lon = app.state.store.serving.query("cell_id == @cell")[["lat", "lon"]].iloc[0]
    assert client.post("/predict/risk", json={"lat": float(lat), "lon": float(lon)}).json()["cell_id"] == cell
    row = app.state.store.day(day).query("cell_id == @cell").iloc[0]
    feats = {k: (None if pd.isna(v) else float(v)) for k, v in row.items() if k not in ("cell_id", "date")}
    r2 = client.post("/predict/risk", json={"features": feats})
    assert r2.status_code == 200 and abs(r2.json()["risk_score"] - body["risk_score"]) < 1e-6


# Bad input gives clear 4xx errors instead of crashing.
def test_predict_risk_errors(client):
    assert client.post("/predict/risk", json={}).status_code == 422
    assert client.post("/predict/risk", json={"features": {"month": 5}}).status_code == 422
    assert client.post("/predict/risk", json={"cell_id": "1_1"}).status_code == 404
    assert client.post("/predict/risk", json={"cell_id": "686_1461", "date": "1999-01-01"}).status_code == 404


# Intensity endpoint takes numeric features.
def test_intensity(client, known):
    cell, day = known
    row = app.state.store.day(day).query("cell_id == @cell").iloc[0]
    feats = {k: (None if pd.isna(v) else float(v)) for k, v in row.items() if k not in ("cell_id", "date")}
    r = client.post("/predict/intensity", json={"features": feats})
    assert r.status_code == 200 and r.json()["frp_if_fire_mw"] >= 0


# File upload: a FIRMS CSV is cleaned and grouped into zones; junk files are rejected.
def test_zones_from_csv(client):
    cell_ids = sorted(app.state.store.forest_cells)[:2]
    rows = []
    for cid in cell_ids:
        r, c = map(int, cid.split("_"))
        rows.append({"latitude": (r + 0.5) * C.CELL, "longitude": (c + 0.5) * C.CELL, "acq_date": "2026-05-20",
                     "acq_time": 900, "confidence": "n", "frp": 5.0, "type": 0})
    rows.append({**rows[0], "confidence": "l"})
    csv = pd.DataFrame(rows).to_csv(index=False).encode()
    r = client.post("/zones/from-csv", files={"file": ("fires.csv", csv, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["counts"]["no_low_confidence"] == 2 and len(body["geojson"]["features"]) == 2
    bad = client.post("/zones/from-csv", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert bad.status_code == 422


# Patrol plan returns N ranked blocks with zones and a full visit order.
def test_patrol(client):
    r = client.post("/recommend/patrol", json={"n_drones": 5, "base_lat": 33.7, "base_lon": 73.0, "range_km": 150})
    assert r.status_code == 200
    blocks = r.json()["blocks"]
    assert len(blocks) == 5 and sorted(b["visit_order"] for b in blocks) == [1, 2, 3, 4, 5]
    assert blocks[0]["priority"] >= blocks[-1]["priority"]


# Forecast and rules endpoints answer.
def test_forecast_and_rules(client):
    assert len(client.get("/forecast/weekly?weeks=2").json()["forecast"]) == 2
    rules = client.get("/rules?min_lift=1").json()
    assert "rules" in rules and all(r["lift"] >= 1 for r in rules["rules"])


# Map layers cover the whole box: forest blocks carry a risk, the rest are marked not kept; 25 weather cells.
def test_map_blocks(client):
    j = client.get("/map/blocks").json()
    kept = [b for b in j["blocks"] if b["kept"]]
    assert len(j["blocks"]) == 38 * 40 and len(kept) == len(app.state.store.forest_cells)
    assert all(0 <= b["risk"] <= 1 and b["weather_id"].startswith("W") for b in kept)
    assert len(j["weather_cells"]) == 25 and sum(w["n_blocks"] for w in j["weather_cells"]) == len(kept)
    assert client.get("/map/blocks?date=1999-01-01").status_code == 404
