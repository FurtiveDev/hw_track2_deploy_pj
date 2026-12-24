# -*- coding: utf-8 -*-
"""Валидация YAML (K8s, CI/CD, Docker Compose, Monitoring), Grafana JSON, Terraform и DAG."""

import ast
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from infrastructure.scripts.validate_terraform import validate_all  # noqa: E402
from scripts.orchestration.retraining_dag import (  # noqa: E402
    check_drift_task,
    validate_new_model_task,
)


def _iter_yaml_files():
    dirs = [
        os.path.join(ROOT, "deployment"),
        os.path.join(ROOT, ".github", "workflows"),
        os.path.join(ROOT, "monitoring"),
    ]
    for base in dirs:
        for dp, _, fns in os.walk(base):
            for fn in fns:
                if fn.endswith((".yml", ".yaml")):
                    yield os.path.join(dp, fn)


def test_all_yaml_files_parse():
    files = list(_iter_yaml_files())
    assert len(files) >= 20
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            docs = list(yaml.safe_load_all(f))
        assert len(docs) >= 1, f"Empty YAML: {fp}"


def test_grafana_dashboard_json_valid():
    dash = os.path.join(
        ROOT, "monitoring", "grafana", "dashboards", "credit_scoring_dashboard.json"
    )
    with open(dash, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["uid"] == "pd-scoring-mlops"
    assert len(data["panels"]) >= 8


def test_terraform_static_validation():
    errors = validate_all(os.path.join(ROOT, "infrastructure"))
    assert errors == [], f"Terraform errors: {errors}"


def test_airflow_dag_syntax_and_callables(tmp_path):
    dag_path = os.path.join(ROOT, "scripts", "orchestration", "retraining_dag.py")
    with open(dag_path, "r", encoding="utf-8") as f:
        ast.parse(f.read(), filename=dag_path)

    s_drift = tmp_path / "drift.json"
    s_drift.write_text(
        json.dumps({"retrain_recommended": True, "drift_share": 0.6}), encoding="utf-8"
    )
    assert check_drift_task(str(s_drift)) == "retrain_model"

    s_ok = tmp_path / "ok.json"
    s_ok.write_text(
        json.dumps({"retrain_recommended": False, "drift_share": 0.05}), encoding="utf-8"
    )
    assert check_drift_task(str(s_ok)) == "skip_retraining"
    assert check_drift_task(str(s_ok), force_retrain=True) == "retrain_model"

    res = validate_new_model_task(
        metrics_path=os.path.join(ROOT, "models", "nn_metrics.json"),
        min_roc_auc=0.75,
    )
    assert res["approved"] is True
    assert res["roc_auc"] >= 0.75
