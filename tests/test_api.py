from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
VALID = {"route_km": 12.0, "stops": 20, "passengers": 60, "hour": 8,
         "temp_c": 25.0, "driver_exp_yr": 5, "weather": "fog", "depot_zone": "North"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid_request():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert "prediction" in r.json()


def test_passengers_above_150_rejected():
    r = client.post("/predict", json={**VALID, "passengers": 151})
    assert r.status_code == 422


def test_negative_experience_rejected():
    r = client.post("/predict", json={**VALID, "driver_exp_yr": -1})
    assert r.status_code == 422


def test_weather_variant_accepted():
    r = client.post("/predict", json={**VALID, "weather": "Rai."})
    assert r.status_code == 200