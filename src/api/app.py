# -*- coding: utf-8 -*-
"""FastAPI сервис кредитного скоринга: ONNX FP32/INT8, A/B-роутинг, Prometheus и JSON-логи."""

import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, Header, HTTPException, Request, Response  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.api.ab_router import ABRouter  # noqa: E402
from src.api.logging_config import configure_logging  # noqa: E402
from src.api.metrics import (  # noqa: E402
    MODEL_LOADED,
    PREDICTION_PROBA,
    PREDICTIONS_TOTAL,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    refresh_drift_gauges,
)
from src.features.build_features import add_features  # noqa: E402
from src.models.train import FEATURES  # noqa: E402

logger = configure_logging(os.getenv("LOG_LEVEL", "INFO"))

ONNX_FP32_PATH = os.getenv("ONNX_FP32_PATH", os.path.join(ROOT, "models", "credit_nn.onnx"))
ONNX_INT8_PATH = os.getenv("ONNX_INT8_PATH", os.path.join(ROOT, "models", "credit_nn_int8.onnx"))
NN_PREPROCESSOR_PATH = os.getenv(
    "NN_PREPROCESSOR_PATH", os.path.join(ROOT, "models", "nn_preprocessor.joblib")
)
GB_MODEL_PATH = os.getenv("GB_MODEL_PATH", os.path.join(ROOT, "models", "model.joblib"))
DRIFT_SUMMARY_PATH = os.getenv(
    "DRIFT_SUMMARY_PATH", os.path.join(ROOT, "monitoring", "reports", "drift_summary.json")
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _make_session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


class ModelRegistry:
    def __init__(self):
        self.onnx_sessions: Dict[str, ort.InferenceSession] = {}
        self.nn_preprocessor = None
        self.gb_pipeline = None
        self.router = ABRouter(
            default_version=os.getenv("MODEL_VERSION_DEFAULT", "v1"),
            v2_weight=float(os.getenv("AB_V2_TRAFFIC_WEIGHT", "0.2")),
            mode=os.getenv("AB_ROUTING_MODE", "weighted"),
        )

    def load_all(self) -> None:
        self.onnx_sessions.clear()
        self.nn_preprocessor = None
        self.gb_pipeline = None

        if os.path.isfile(NN_PREPROCESSOR_PATH):
            self.nn_preprocessor = joblib.load(NN_PREPROCESSOR_PATH)

        for ver, path in (("v1", ONNX_FP32_PATH), ("v2", ONNX_INT8_PATH)):
            if os.path.isfile(path) and self.nn_preprocessor is not None:
                self.onnx_sessions[ver] = _make_session(path)
                MODEL_LOADED.labels(model_version=ver).set(1)
            else:
                MODEL_LOADED.labels(model_version=ver).set(0)

        if os.path.isfile(GB_MODEL_PATH):
            self.gb_pipeline = joblib.load(GB_MODEL_PATH)
            MODEL_LOADED.labels(model_version="gb").set(1)
        else:
            MODEL_LOADED.labels(model_version="gb").set(0)

        refresh_drift_gauges(DRIFT_SUMMARY_PATH)
        logger.info(
            "Models initialized",
            extra={"structured": {"loaded_models": self.available_versions()}},
        )

    def available_versions(self) -> List[str]:
        versions = list(self.onnx_sessions.keys())
        if self.gb_pipeline is not None:
            versions.append("gb")
        return versions

    def predict_batch(self, df_features: pd.DataFrame, version: str) -> np.ndarray:
        if version in self.onnx_sessions and self.nn_preprocessor is not None:
            x_np = np.asarray(
                self.nn_preprocessor.transform(df_features[FEATURES]), dtype=np.float32
            )
            sess = self.onnx_sessions[version]
            in_name = sess.get_inputs()[0].name
            logits = sess.run(None, {in_name: x_np})[0]
            return _sigmoid(logits.ravel())
        if version == "gb" and self.gb_pipeline is not None:
            return np.asarray(self.gb_pipeline.predict_proba(df_features)[:, 1], dtype=np.float64)
        raise ValueError(f"Model version '{version}' is not loaded")


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load_all()
    yield


app = FastAPI(
    title="PD Scoring API",
    description="Промышленный сервис кредитного скоринга (ONNX FP32/INT8, A/B-роутинг, Prometheus)",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def track_http_errors(request: Request, call_next):
    endpoint = request.url.path
    try:
        response = await call_next(request)
    except Exception:
        REQUESTS_TOTAL.labels(endpoint=endpoint, status="500", model_version="error").inc()
        logger.exception("Unhandled exception", extra={"structured": {"endpoint": endpoint}})
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})
    if response.status_code >= 400 and endpoint in ("/predict", "/predict/batch"):
        if response.status_code not in (400, 503):
            REQUESTS_TOTAL.labels(
                endpoint=endpoint, status=str(response.status_code), model_version="validation"
            ).inc()
    return response


class ClientFeatures(BaseModel):
    LIMIT_BAL: float = Field(..., json_schema_extra={"example": 200000.0}, ge=0)
    SEX: int = Field(..., json_schema_extra={"example": 2})
    EDUCATION: int = Field(..., json_schema_extra={"example": 2})
    MARRIAGE: int = Field(..., json_schema_extra={"example": 1})
    AGE: int = Field(..., json_schema_extra={"example": 30}, ge=18, le=120)
    PAY_0: int = Field(..., json_schema_extra={"example": 0})
    PAY_2: int = Field(..., json_schema_extra={"example": 0})
    PAY_3: int = Field(..., json_schema_extra={"example": 0})
    PAY_4: int = Field(..., json_schema_extra={"example": 0})
    PAY_5: int = Field(..., json_schema_extra={"example": 0})
    PAY_6: int = Field(..., json_schema_extra={"example": 0})
    BILL_AMT1: float = Field(..., json_schema_extra={"example": 10000.0})
    BILL_AMT2: float = Field(..., json_schema_extra={"example": 9000.0})
    BILL_AMT3: float = Field(..., json_schema_extra={"example": 8000.0})
    BILL_AMT4: float = Field(..., json_schema_extra={"example": 7000.0})
    BILL_AMT5: float = Field(..., json_schema_extra={"example": 6000.0})
    BILL_AMT6: float = Field(..., json_schema_extra={"example": 5000.0})
    PAY_AMT1: float = Field(..., json_schema_extra={"example": 1200.0})
    PAY_AMT2: float = Field(..., json_schema_extra={"example": 1200.0})
    PAY_AMT3: float = Field(..., json_schema_extra={"example": 1200.0})
    PAY_AMT4: float = Field(..., json_schema_extra={"example": 1200.0})
    PAY_AMT5: float = Field(..., json_schema_extra={"example": 1200.0})
    PAY_AMT6: float = Field(..., json_schema_extra={"example": 1200.0})


class BatchRequest(BaseModel):
    items: List[ClientFeatures] = Field(..., min_length=1, max_length=256)


@app.get("/")
def root():
    loaded = registry.available_versions()
    return {
        "status": "ok",
        "version": "2.0.0",
        "model_loaded": len(loaded) > 0,
        "loaded_models": loaded,
    }


@app.get("/health")
def health():
    loaded = registry.available_versions()
    return {"status": "ok", "model_loaded": len(loaded) > 0, "loaded_models": loaded}


@app.get("/ready")
def ready():
    loaded = registry.available_versions()
    if not loaded:
        raise HTTPException(status_code=503, detail="No models loaded")
    return {"status": "ready", "loaded_models": loaded}


@app.get("/models/info")
def models_info():
    return {
        "loaded_models": registry.available_versions(),
        "default_version": registry.router.default_version,
        "ab_v2_traffic_weight": registry.router.v2_weight,
        "onnx_fp32_path": ONNX_FP32_PATH,
        "onnx_int8_path": ONNX_INT8_PATH,
        "gb_model_path": GB_MODEL_PATH,
    }


@app.get("/ab/stats")
def ab_stats():
    return registry.router.get_stats()


@app.get("/metrics")
def metrics():
    refresh_drift_gauges(DRIFT_SUMMARY_PATH)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(
    client: ClientFeatures,
    x_model_version: Optional[str] = Header(default=None, alias="X-Model-Version"),
    x_client_id: Optional[str] = Header(default=None, alias="X-Client-Id"),
):
    available = registry.available_versions()
    if not available:
        REQUESTS_TOTAL.labels(endpoint="/predict", status="503", model_version="none").inc()
        raise HTTPException(status_code=503, detail="Модели не загружены")

    if x_model_version and x_model_version not in available:
        REQUESTS_TOTAL.labels(
            endpoint="/predict", status="400", model_version=x_model_version
        ).inc()
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестная версия модели '{x_model_version}'. Доступны: {available}",
        )

    version, routing_mode = registry.router.select_version(
        available_versions=available,
        override=x_model_version,
        client_id=x_client_id,
    )
    t0 = time.perf_counter()
    raw = pd.DataFrame([client.model_dump()])
    features = add_features(raw)
    proba = float(registry.predict_batch(features, version)[0])
    elapsed_s = time.perf_counter() - t0
    latency_ms = round(elapsed_s * 1000.0, 3)
    default_cls = int(proba >= 0.5)

    REQUESTS_TOTAL.labels(endpoint="/predict", status="200", model_version=version).inc()
    REQUEST_LATENCY_SECONDS.labels(endpoint="/predict", model_version=version).observe(elapsed_s)
    PREDICTIONS_TOTAL.labels(model_version=version, default_class=str(default_cls)).inc()
    PREDICTION_PROBA.labels(model_version=version).observe(proba)
    registry.router.record(version, proba, latency_ms)

    logger.info(
        "prediction",
        extra={
            "structured": {
                "endpoint": "/predict",
                "model_version": version,
                "routing_mode": routing_mode,
                "default_class": default_cls,
                "probability": round(proba, 4),
                "latency_ms": latency_ms,
            }
        },
    )

    return {
        "default_class": default_cls,
        "probability": round(proba, 4),
        "probability_no_default": round(1.0 - proba, 4),
        "model_version": version,
        "routing_mode": routing_mode,
        "latency_ms": latency_ms,
    }


@app.post("/predict/batch")
def predict_batch(
    req: BatchRequest,
    x_model_version: Optional[str] = Header(default=None, alias="X-Model-Version"),
):
    available = registry.available_versions()
    if not available:
        REQUESTS_TOTAL.labels(endpoint="/predict/batch", status="503", model_version="none").inc()
        raise HTTPException(status_code=503, detail="Модели не загружены")

    if x_model_version and x_model_version not in available:
        REQUESTS_TOTAL.labels(
            endpoint="/predict/batch", status="400", model_version=x_model_version
        ).inc()
        raise HTTPException(
            status_code=400, detail=f"Неизвестная версия модели '{x_model_version}'"
        )

    version, routing_mode = registry.router.select_version(
        available_versions=available,
        override=x_model_version,
    )
    t0 = time.perf_counter()
    raw = pd.DataFrame([item.model_dump() for item in req.items])
    features = add_features(raw)
    probs = registry.predict_batch(features, version)
    elapsed_s = time.perf_counter() - t0
    latency_ms = round(elapsed_s * 1000.0, 3)

    REQUESTS_TOTAL.labels(endpoint="/predict/batch", status="200", model_version=version).inc()
    REQUEST_LATENCY_SECONDS.labels(endpoint="/predict/batch", model_version=version).observe(
        elapsed_s
    )

    results = []
    for p in probs:
        pf = float(p)
        cls = int(pf >= 0.5)
        PREDICTIONS_TOTAL.labels(model_version=version, default_class=str(cls)).inc()
        PREDICTION_PROBA.labels(model_version=version).observe(pf)
        registry.router.record(version, pf, latency_ms / max(len(probs), 1))
        results.append(
            {
                "default_class": cls,
                "probability": round(pf, 4),
                "probability_no_default": round(1.0 - pf, 4),
            }
        )

    return {
        "model_version": version,
        "routing_mode": routing_mode,
        "count": len(results),
        "latency_ms": latency_ms,
        "predictions": results,
    }
