# -*- coding: utf-8 -*-
"""Prometheus-метрики сервиса кредитного скоринга и показатели дрифта."""

import json
import os

from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter(
    "pd_scoring_requests_total",
    "Total HTTP requests processed by PD scoring API",
    ["endpoint", "status", "model_version"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "pd_scoring_request_latency_seconds",
    "Inference request latency in seconds",
    ["endpoint", "model_version"],
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

PREDICTIONS_TOTAL = Counter(
    "pd_scoring_predictions_total",
    "Total predictions by model version and predicted class",
    ["model_version", "default_class"],
)

PREDICTION_PROBA = Histogram(
    "pd_scoring_probability",
    "Distribution of predicted default probabilities",
    ["model_version"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

MODEL_LOADED = Gauge(
    "pd_scoring_model_loaded",
    "Whether a given model version is loaded (1) or not (0)",
    ["model_version"],
)

DATA_DRIFT_SHARE = Gauge(
    "pd_scoring_data_drift_share",
    "Latest share of drifted features from Evidently / statistical drift monitor",
)

MAX_PSI = Gauge(
    "pd_scoring_max_psi",
    "Latest maximum PSI across monitored features",
)

MODEL_ROC_AUC = Gauge(
    "pd_scoring_model_roc_auc",
    "Latest evaluated model ROC-AUC from drift monitor",
)


def refresh_drift_gauges(summary_path: str) -> bool:
    if not summary_path or not os.path.isfile(summary_path):
        return False
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "drift_share" in data:
            DATA_DRIFT_SHARE.set(float(data["drift_share"]))
        if "max_psi" in data:
            MAX_PSI.set(float(data["max_psi"]))
        perf = data.get("performance", {})
        cur_auc = perf.get("current_roc_auc")
        if cur_auc is not None:
            MODEL_ROC_AUC.set(float(cur_auc))
        return True
    except (OSError, ValueError, TypeError):
        return False
