# -*- coding: utf-8 -*-
"""Интеграционные тесты FastAPI сервиса: health, ONNX v1/v2/gb, A/B-роутинг и Prometheus."""

import os
import sys

from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.api.ab_router import ABRouter  # noqa: E402
from src.api.app import app  # noqa: E402

SAMPLE_CLIENT = {
    "LIMIT_BAL": 200000.0,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 30,
    "PAY_0": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 15000.0,
    "BILL_AMT2": 14000.0,
    "BILL_AMT3": 12000.0,
    "BILL_AMT4": 10000.0,
    "BILL_AMT5": 8000.0,
    "BILL_AMT6": 5000.0,
    "PAY_AMT1": 2000.0,
    "PAY_AMT2": 1800.0,
    "PAY_AMT3": 1500.0,
    "PAY_AMT4": 1200.0,
    "PAY_AMT5": 1000.0,
    "PAY_AMT6": 1000.0,
}


def test_health_ready_and_models_info():
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert "v1" in body["loaded_models"]
        assert "v2" in body["loaded_models"]

        r_ready = client.get("/ready")
        assert r_ready.status_code == 200

        r_info = client.get("/models/info")
        assert r_info.status_code == 200
        assert "ab_v2_traffic_weight" in r_info.json()


def test_predict_override_versions_and_batch():
    with TestClient(app) as client:
        for ver in ("v1", "v2", "gb"):
            if ver == "gb" and "gb" not in client.get("/health").json()["loaded_models"]:
                continue
            r = client.post("/predict", json=SAMPLE_CLIENT, headers={"X-Model-Version": ver})
            assert r.status_code == 200
            data = r.json()
            assert data["model_version"] == ver
            assert data["routing_mode"] == "override"
            assert 0.0 <= data["probability"] <= 1.0
            assert data["default_class"] in (0, 1)

        r_bad = client.post("/predict", json=SAMPLE_CLIENT, headers={"X-Model-Version": "unknown"})
        assert r_bad.status_code == 400

        r_batch = client.post(
            "/predict/batch",
            json={"items": [SAMPLE_CLIENT, SAMPLE_CLIENT]},
            headers={"X-Model-Version": "v2"},
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 2
        assert r_batch.json()["model_version"] == "v2"


def test_ab_stats_and_prometheus_metrics():
    with TestClient(app) as client:
        for i in range(10):
            r = client.post("/predict", json=SAMPLE_CLIENT, headers={"X-Client-Id": f"user-{i}"})
            assert r.status_code == 200

        stats = client.get("/ab/stats").json()
        assert stats["total_requests"] >= 10

        m = client.get("/metrics")
        assert m.status_code == 200
        text = m.text
        assert "pd_scoring_requests_total" in text
        assert "pd_scoring_request_latency_seconds" in text
        assert "pd_scoring_model_loaded" in text


def test_ab_router_weighted_distribution():
    router = ABRouter(default_version="v1", v2_weight=0.25, seed=42)
    counts = {"v1": 0, "v2": 0}
    for _ in range(1000):
        ver, mode = router.select_version(["v1", "v2"])
        assert mode == "ab_weighted"
        counts[ver] += 1
    assert 0.19 <= counts["v2"] / 1000.0 <= 0.31
