# -*- coding: utf-8 -*-
"""Обучение нейросетевой PD-модели (PyTorch MLP) без утечки тестовой выборки."""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src.features.build_features import add_features  # noqa: E402
from src.models.nn_model import CreditScoringNN  # noqa: E402
from src.models.train import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
)


def set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dense_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, preds, average="binary", zero_division=0
    )
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
    }


def main():
    parser = argparse.ArgumentParser(description="Обучение PyTorch MLP для PD-скоринга")
    parser.add_argument(
        "--data", default=os.path.join(ROOT, "data", "processed", "processed.csv")
    )
    parser.add_argument("--models-dir", default=os.path.join(ROOT, "models"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(RANDOM_STATE)
    os.makedirs(args.models_dir, exist_ok=True)

    df = pd.read_csv(args.data)
    df = add_features(df)
    X = df[FEATURES]
    y = df[TARGET].astype(np.float32).values

    # Отложенная тестовая выборка (20%), совпадающая с базовым sklearn-пайплайном
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    # Выделяем validation-выборку (20% от train_full = 16% всего датасета)
    # для выбора лучшего чекпойнта и порога F1 без утечки test
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )

    preprocessor = make_dense_preprocessor()
    X_train_np = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    X_val_np = np.asarray(preprocessor.transform(X_val), dtype=np.float32)
    X_test_np = np.asarray(preprocessor.transform(X_test), dtype=np.float32)

    in_features = X_train_np.shape[1]
    print(f"Train: {X_train_np.shape}, Val: {X_val_np.shape}, Test: {X_test_np.shape}")

    train_ds = TensorDataset(
        torch.from_numpy(X_train_np),
        torch.from_numpy(y_train).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CreditScoringNN(
        in_features=in_features, hidden_dims=(128, 64, 32), dropout=0.2
    ).to(device)

    # Стандартный BCEWithLogitsLoss сохраняет естественную калибровку вероятностей PD
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_auc = -1.0
    best_state = None
    history = []

    X_val_t = torch.from_numpy(X_val_np).to(device)
    X_test_t = torch.from_numpy(X_test_np).to(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()

        avg_loss = total_loss / len(train_ds)
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy().ravel()
        val_auc = float(roc_auc_score(y_val, val_probs))
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_roc_auc": val_auc})

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} - loss: {avg_loss:.4f} "
                f"- val ROC-AUC: {val_auc:.4f}"
            )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs_best = torch.sigmoid(model(X_val_t)).cpu().numpy().ravel()
        test_probs_best = torch.sigmoid(model(X_test_t)).cpu().numpy().ravel()

    # Подбор порога F1 выполняется строго на validation-выборке
    best_thr, best_val_f1 = 0.5, evaluate_probs(y_val, val_probs_best, threshold=0.5)["f1"]
    for thr in np.linspace(0.2, 0.6, 41):
        m = evaluate_probs(y_val, val_probs_best, threshold=float(thr))
        if m["f1"] > best_val_f1:
            best_val_f1 = m["f1"]
            best_thr = float(thr)

    # Финальная честная оценка на нетронутой тестовой выборке
    metrics_05 = evaluate_probs(y_test, test_probs_best, threshold=0.5)
    metrics_opt = evaluate_probs(y_test, test_probs_best, threshold=best_thr)
    val_metrics_05 = evaluate_probs(y_val, val_probs_best, threshold=0.5)

    preproc_path = os.path.join(args.models_dir, "nn_preprocessor.joblib")
    joblib.dump(preprocessor, preproc_path)

    ckpt_path = os.path.join(args.models_dir, "credit_nn.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": in_features,
            "hidden_dims": (128, 64, 32),
            "dropout": 0.2,
            "threshold_f1_opt": best_thr,
            "device_trained": str(device),
        },
        ckpt_path,
    )

    out_metrics = {
        "model_name": "CreditScoringNN (PyTorch MLP)",
        "architecture": f"{in_features} -> 128 -> 64 -> 32 -> 1",
        "in_features": in_features,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "epochs": args.epochs,
        "selection_split": "val (16% stratified holdout from train_full)",
        "val_metrics_threshold_0_5": val_metrics_05,
        "metrics_threshold_0_5": metrics_05,
        "metrics_best_f1": metrics_opt,
        "train_samples": int(len(X_train_np)),
        "val_samples": int(len(X_val_np)),
        "test_samples": int(len(X_test_np)),
        "history": history,
    }
    metrics_path = os.path.join(args.models_dir, "nn_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(out_metrics, f, indent=2, ensure_ascii=False)

    print(
        f"Saved model: {ckpt_path} | val ROC-AUC: {val_metrics_05['roc_auc']:.4f} | "
        f"test ROC-AUC: {metrics_05['roc_auc']:.4f} | F1@0.5: {metrics_05['f1']:.4f} | "
        f"F1@{best_thr:.2f}: {metrics_opt['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
