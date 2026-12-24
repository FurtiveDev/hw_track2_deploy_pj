# -*- coding: utf-8 -*-
"""Мониторинг data drift, concept drift и model performance decay (Evidently AI + PSI/KS)."""

import argparse
import html
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from src.features.build_features import add_features  # noqa: E402
from src.models.train import FEATURES, RANDOM_STATE, TARGET  # noqa: E402

MONITORED_NUMERIC = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "BILL_AMT1",
    "BILL_AMT2",
    "PAY_AMT1",
    "pay_mean_delay",
    "pay_max_delay",
    "pay_late_count",
    "bill_total",
    "pay_total",
    "pay_to_bill_ratio",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    cur = np.asarray(cur, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts = np.histogram(ref, bins=edges)[0]
    cur_counts = np.histogram(cur, bins=edges)[0]
    ref_pct = np.clip(ref_counts / max(len(ref), 1), 1e-4, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), 1e-4, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def predict_onnx(onnx_path: str, preproc_path: str, df_features: pd.DataFrame) -> np.ndarray:
    preproc = joblib.load(preproc_path)
    x_np = np.asarray(preproc.transform(df_features[FEATURES]), dtype=np.float32)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    logits = sess.run(None, {in_name: x_np})[0]
    return _sigmoid(logits.ravel())


def simulate_production_drift(df: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
    """Формирует сдвинутый срез данных для демонстрации детекции data/concept drift."""
    rng = np.random.default_rng(seed)
    shifted = df.copy()
    lim_mult = rng.uniform(0.65, 0.90, len(shifted))
    shifted["LIMIT_BAL"] = np.clip(shifted["LIMIT_BAL"] * lim_mult, 10000, None)
    shifted["BILL_AMT1"] = shifted["BILL_AMT1"] * rng.uniform(1.10, 1.45, len(shifted))
    shifted["AGE"] = np.clip(shifted["AGE"] + rng.integers(-4, 2, len(shifted)), 21, 79)
    mask_delay = rng.random(len(shifted)) < 0.30
    shifted.loc[mask_delay, "PAY_0"] = np.clip(shifted.loc[mask_delay, "PAY_0"] + 1, -2, 8)
    shifted = add_features(shifted)
    high_bill = shifted["bill_total"] > shifted["bill_total"].quantile(0.75)
    flip_mask = high_bill & (rng.random(len(shifted)) < 0.18)
    shifted.loc[flip_mask, TARGET] = 1
    return shifted


def try_evidently_report(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, out_html: str
) -> Tuple[bool, str]:
    """Строит отчет через evidently; при ошибке возвращает причину исключения."""
    try:
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset
        except ImportError:
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=ref_df, current_data=cur_df)
        if hasattr(snapshot, "save_html"):
            snapshot.save_html(out_html)
        else:
            report.save_html(out_html)
        return True, ""
    except Exception as exc:
        msg = re.sub(r"\([^)]*[\\/][^)]*\)", "(<local_path>)", str(exc))
        return False, f"{type(exc).__name__}: {msg}"


def render_fallback_html(summary: dict, out_html: str) -> None:
    rows_html = []
    for f in summary["feature_reports"]:
        status = "DRIFT" if f["drift_detected"] else "OK"
        color = "#b91c1c" if f["drift_detected"] else "#166534"
        rows_html.append(
            f"<tr><td>{html.escape(f['feature'])}</td>"
            f"<td>{f['psi']:.4f}</td>"
            f"<td>{f['ks_stat']:.4f}</td>"
            f"<td>{f['ks_pvalue']:.2e}</td>"
            f"<td>{f['ref_mean']:.2f}</td>"
            f"<td>{f['cur_mean']:.2f}</td>"
            f"<td style='color:{color};font-weight:700'>{status}</td></tr>"
        )
    perf = summary["performance"]
    cd = summary["concept_drift"]
    retrain_lbl = "ДА" if summary["retrain_recommended"] else "НЕТ"
    doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <title>Отчет по дрифту и качеству модели</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 28px; color: #1e293b;
           background: #f8fafc; }}
    h1 {{ color: #1b365d; }}
    .meta {{ background: white; border: 1px solid #cbd5e1; border-radius: 8px;
             padding: 14px 18px; margin-bottom: 18px; }}
    table {{ border-collapse: collapse; width: 100%; background: white; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: right; font-size: 13px; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #1b365d; color: white; }}
  </style>
</head>
<body>
  <h1>Отчет мониторинга дрифта и деградации модели</h1>
  <div class="meta">
    <div><strong>Дата:</strong> {html.escape(summary['generated_at'])}</div>
    <div><strong>Движок:</strong> {html.escape(summary['engine'])}</div>
    <div><strong>Доля признаков с дрифтом:</strong> {summary['drift_share']:.2%} (порог 30%)</div>
    <div><strong>Макс. PSI:</strong> {summary['max_psi']:.4f}</div>
    <div><strong>Prediction drift PSI:</strong> {summary['prediction_drift_psi']:.4f}</div>
    <div><strong>Concept drift (сдвиг доли дефолтов):</strong>
      {cd['delta_target_rate']:+.4f}</div>
    <div><strong>ROC-AUC (ref / cur):</strong>
      {perf['reference_roc_auc']:.4f} / {perf['current_roc_auc']:.4f}
      (падение {perf['roc_auc_drop']:.4f})</div>
    <div><strong>Рекомендация переобучения:</strong> {retrain_lbl}</div>
  </div>
  <table>
    <thead>
      <tr><th>Признак</th><th>PSI</th><th>KS</th><th>p-value</th>
      <th>Ref mean</th><th>Cur mean</th><th>Статус</th></tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)


def compute_drift_summary(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    ref_probs: np.ndarray,
    cur_probs: np.ndarray,
    engine: str = "scipy_psi_ks",
    psi_threshold: float = 0.20,
    drift_share_threshold: float = 0.30,
    auc_drop_threshold: float = 0.03,
) -> dict:
    feature_reports: List[Dict] = []
    drifted_features: List[str] = []
    max_psi = 0.0

    for col in MONITORED_NUMERIC:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        r_vals = ref_df[col].astype(float).values
        c_vals = cur_df[col].astype(float).values
        psi_val = compute_psi(r_vals, c_vals)
        ks_stat, ks_p = ks_2samp(r_vals, c_vals)
        is_drifted = bool(psi_val >= psi_threshold or (ks_p < 0.01 and ks_stat >= 0.08))
        if is_drifted:
            drifted_features.append(col)
        max_psi = max(max_psi, psi_val)
        feature_reports.append(
            {
                "feature": col,
                "psi": round(psi_val, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": float(ks_p),
                "ref_mean": round(float(np.mean(r_vals)), 3),
                "cur_mean": round(float(np.mean(c_vals)), 3),
                "drift_detected": is_drifted,
            }
        )

    total_checked = max(len(feature_reports), 1)
    drift_share = len(drifted_features) / total_checked

    ref_y = ref_df[TARGET].astype(int).values
    cur_y = cur_df[TARGET].astype(int).values
    pred_psi = compute_psi(ref_probs, cur_probs)
    ref_rate = float(np.mean(ref_y))
    cur_rate = float(np.mean(cur_y))
    delta_rate = cur_rate - ref_rate

    ref_auc = float(roc_auc_score(ref_y, ref_probs))
    cur_auc = float(roc_auc_score(cur_y, cur_probs))
    _, _, ref_f1, _ = precision_recall_fscore_support(
        ref_y, (ref_probs >= 0.5).astype(int), average="binary", zero_division=0
    )
    _, _, cur_f1, _ = precision_recall_fscore_support(
        cur_y, (cur_probs >= 0.5).astype(int), average="binary", zero_division=0
    )
    auc_drop = ref_auc - cur_auc
    concept_drift_detected = bool(abs(delta_rate) >= 0.03 or pred_psi >= 0.15)
    perf_decay = bool(auc_drop >= auc_drop_threshold or cur_auc < 0.72)

    retrain_recommended = bool(
        drift_share >= drift_share_threshold or concept_drift_detected or perf_decay
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "engine": engine,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "drift_share": round(float(drift_share), 4),
        "drift_share_threshold": drift_share_threshold,
        "max_psi": round(float(max_psi), 4),
        "prediction_drift_psi": round(float(pred_psi), 4),
        "drifted_features": drifted_features,
        "concept_drift": {
            "reference_target_rate": round(ref_rate, 4),
            "current_target_rate": round(cur_rate, 4),
            "delta_target_rate": round(delta_rate, 4),
            "detected": concept_drift_detected,
        },
        "performance": {
            "reference_roc_auc": round(ref_auc, 4),
            "current_roc_auc": round(cur_auc, 4),
            "roc_auc_drop": round(float(auc_drop), 4),
            "reference_f1": round(float(ref_f1), 4),
            "current_f1": round(float(cur_f1), 4),
            "decay_detected": perf_decay,
        },
        "retrain_recommended": retrain_recommended,
        "feature_reports": feature_reports,
    }


def main():
    parser = argparse.ArgumentParser(description="Мониторинг дрифта и деградации PD-модели")
    parser.add_argument(
        "--data", default=os.path.join(ROOT, "data", "processed", "processed.csv")
    )
    parser.add_argument("--onnx", default=os.path.join(ROOT, "models", "credit_nn.onnx"))
    parser.add_argument(
        "--preproc", default=os.path.join(ROOT, "models", "nn_preprocessor.joblib")
    )
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "monitoring", "reports"))
    parser.add_argument(
        "--simulate-drift",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Симулировать production-сдвиг (--no-simulate-drift для чистого среза)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.data)
    df = add_features(df)

    # Эталонная оценка берется строго из отложенной test-выборки (20%), не из train
    _, test_df = train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    ref_df, cur_raw = train_test_split(
        test_df, test_size=0.5, stratify=test_df[TARGET], random_state=RANDOM_STATE
    )
    ref_df = ref_df.reset_index(drop=True)
    cur_raw = cur_raw.reset_index(drop=True)
    cur_df = simulate_production_drift(cur_raw) if args.simulate_drift else cur_raw

    ref_probs = predict_onnx(args.onnx, args.preproc, ref_df)
    cur_probs = predict_onnx(args.onnx, args.preproc, cur_df)

    out_html = os.path.join(args.out_dir, "drift_report.html")
    used_evidently, ev_err = try_evidently_report(
        ref_df[MONITORED_NUMERIC], cur_df[MONITORED_NUMERIC], out_html
    )
    engine_label = "evidently" if used_evidently else f"scipy_psi_ks_fallback ({ev_err})"

    summary = compute_drift_summary(ref_df, cur_df, ref_probs, cur_probs, engine=engine_label)
    if not used_evidently:
        render_fallback_html(summary, out_html)

    out_json = os.path.join(args.out_dir, "drift_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"Drift report saved ({engine_label}): "
        f"drift_share={summary['drift_share']:.2%}, max_psi={summary['max_psi']:.4f}, "
        f"retrain={summary['retrain_recommended']}"
    )


if __name__ == "__main__":
    main()
