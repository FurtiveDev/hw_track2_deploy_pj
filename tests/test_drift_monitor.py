# -*- coding: utf-8 -*-
"""Тесты модуля мониторинга дрифта и деградации модели."""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from monitoring.drift_monitor import compute_drift_summary, compute_psi  # noqa: E402
from src.features.build_features import add_features  # noqa: E402


def test_compute_psi_behavior():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, 1000)
    b_same = rng.normal(0.0, 1.0, 1000)
    b_shift = rng.normal(2.5, 1.0, 1000)
    assert compute_psi(a, b_same) < 0.08
    assert compute_psi(a, b_shift) > 0.5


def test_drift_summary_file_exists_and_valid():
    summary_path = os.path.join(ROOT, "monitoring", "reports", "drift_summary.json")
    html_path = os.path.join(ROOT, "monitoring", "reports", "drift_report.html")
    assert os.path.isfile(summary_path)
    assert os.path.isfile(html_path)
    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)
    for key in (
        "drift_share",
        "max_psi",
        "prediction_drift_psi",
        "concept_drift",
        "performance",
        "retrain_recommended",
        "feature_reports",
    ):
        assert key in s
    assert 0.0 <= s["drift_share"] <= 1.0
    assert len(s["feature_reports"]) >= 10


def _make_sample_df(rows: int = 400) -> pd.DataFrame:
    csv_path = os.path.join(ROOT, "data", "processed", "processed.csv")
    if os.path.isfile(csv_path):
        return add_features(pd.read_csv(csv_path).head(rows))
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "LIMIT_BAL": rng.integers(10000, 500000, rows).astype(float),
            "SEX": rng.choice([1, 2], rows),
            "EDUCATION": rng.choice([1, 2, 3, 4], rows),
            "MARRIAGE": rng.choice([1, 2, 3], rows),
            "AGE": rng.integers(21, 70, rows),
            "PAY_0": rng.integers(-2, 4, rows),
            "PAY_2": rng.integers(-2, 4, rows),
            "PAY_3": rng.integers(-2, 4, rows),
            "PAY_4": rng.integers(-2, 4, rows),
            "PAY_5": rng.integers(-2, 4, rows),
            "PAY_6": rng.integers(-2, 4, rows),
            "BILL_AMT1": rng.uniform(0, 80000, rows),
            "BILL_AMT2": rng.uniform(0, 80000, rows),
            "BILL_AMT3": rng.uniform(0, 80000, rows),
            "BILL_AMT4": rng.uniform(0, 80000, rows),
            "BILL_AMT5": rng.uniform(0, 80000, rows),
            "BILL_AMT6": rng.uniform(0, 80000, rows),
            "PAY_AMT1": rng.uniform(0, 15000, rows),
            "PAY_AMT2": rng.uniform(0, 15000, rows),
            "PAY_AMT3": rng.uniform(0, 15000, rows),
            "PAY_AMT4": rng.uniform(0, 15000, rows),
            "PAY_AMT5": rng.uniform(0, 15000, rows),
            "PAY_AMT6": rng.uniform(0, 15000, rows),
            "default": rng.choice([0, 1], rows, p=[0.78, 0.22]),
        }
    )
    return add_features(df)


def test_drift_summary_no_drift_flag():
    df = _make_sample_df(400)
    rng = np.random.default_rng(1)
    probs = np.clip(0.2 + 0.5 * df["default"].values + rng.normal(0, 0.1, len(df)), 0.01, 0.99)
    summary = compute_drift_summary(df, df, probs, probs)
    assert summary["drift_share"] == 0.0
    assert summary["performance"]["roc_auc_drop"] == 0.0
    assert summary["retrain_recommended"] is False
