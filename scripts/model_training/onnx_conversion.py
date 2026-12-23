# -*- coding: utf-8 -*-
"""Конвертация PyTorch MLP в ONNX, оптимизация (INT8 quantization и pruning) и валидация."""

import argparse
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.utils.prune as prune  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.features.build_features import add_features  # noqa: E402
from src.models.nn_model import CreditScoringNN  # noqa: E402
from src.models.train import FEATURES, RANDOM_STATE, TARGET  # noqa: E402


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def eval_variant(
    y_true: np.ndarray, probs: np.ndarray, ref_probs: np.ndarray, threshold: float = 0.5
):
    preds = (probs >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, preds, average="binary", zero_division=0
    )
    diff = np.abs(probs - ref_probs)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "max_abs_diff_vs_pt": float(np.max(diff)),
        "mean_abs_diff_vs_pt": float(np.mean(diff)),
    }


def export_to_onnx(model: nn.Module, in_features: int, out_path: str, opset: int = 17) -> None:
    model.eval()
    dummy = torch.randn(1, in_features, dtype=torch.float32)
    try:
        # Предпочитаем классический TorchScript exporter для компактного графа MatMul/Gemm
        torch.onnx.export(
            model,
            dummy,
            out_path,
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            out_path,
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        )
    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)


def run_onnx(onnx_path: str, X_np: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    logits = sess.run(None, {in_name: X_np})[0]
    return sigmoid(logits.ravel())


def main():
    parser = argparse.ArgumentParser(description="Экспорт и оптимизация модели в ONNX")
    parser.add_argument("--data", default=os.path.join(ROOT, "data", "processed", "processed.csv"))
    parser.add_argument("--models-dir", default=os.path.join(ROOT, "models"))
    parser.add_argument("--prune-amount", type=float, default=0.30)
    args = parser.parse_args()

    ckpt_path = os.path.join(args.models_dir, "credit_nn.pt")
    preproc_path = os.path.join(args.models_dir, "nn_preprocessor.joblib")
    onnx_fp32_path = os.path.join(args.models_dir, "credit_nn.onnx")
    onnx_int8_path = os.path.join(args.models_dir, "credit_nn_int8.onnx")
    onnx_pruned_path = os.path.join(args.models_dir, "credit_nn_pruned.onnx")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    in_features = int(ckpt["in_features"])
    hidden_dims = tuple(ckpt.get("hidden_dims", (128, 64, 32)))
    dropout = float(ckpt.get("dropout", 0.2))

    model = CreditScoringNN(in_features=in_features, hidden_dims=hidden_dims, dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Загрузка тестовой выборки (та же стратифицированная разбивка, random_state=42)
    df = pd.read_csv(args.data)
    df = add_features(df)
    _, X_test, _, y_test = train_test_split(
        df[FEATURES],
        df[TARGET].astype(np.float32).values,
        test_size=0.2,
        stratify=df[TARGET].astype(np.float32).values,
        random_state=RANDOM_STATE,
    )
    preprocessor = joblib.load(preproc_path)
    X_test_np = np.asarray(preprocessor.transform(X_test), dtype=np.float32)

    # 1. Эталон PyTorch FP32
    with torch.no_grad():
        pt_probs = torch.sigmoid(model(torch.from_numpy(X_test_np))).numpy().ravel()

    # 2. Экспорт ONNX FP32 и проверка корректности
    export_to_onnx(model, in_features, onnx_fp32_path, opset=17)
    onnx_fp32_probs = run_onnx(onnx_fp32_path, X_test_np)

    # 3. Динамическая квантизация INT8 (Linear/MatMul/Gemm)
    quantize_dynamic(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    onnx_int8_check = onnx.load(onnx_int8_path)
    onnx.checker.check_model(onnx_int8_check)
    onnx_int8_probs = run_onnx(onnx_int8_path, X_test_np)

    # 4. L1 unstructured pruning (30% весов линейных слоев)
    pruned_model = copy.deepcopy(model)
    pruned_layers = 0
    total_weights = 0
    zero_weights = 0
    for module in pruned_model.modules():
        if isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name="weight", amount=args.prune_amount)
            prune.remove(module, "weight")
            pruned_layers += 1
            w = module.weight.detach().numpy()
            total_weights += int(w.size)
            zero_weights += int(np.sum(w == 0))
    export_to_onnx(pruned_model, in_features, onnx_pruned_path, opset=17)
    onnx_pruned_probs = run_onnx(onnx_pruned_path, X_test_np)

    report = {
        "in_features": in_features,
        "test_samples": int(len(X_test_np)),
        "prune_amount": args.prune_amount,
        "pruned_layers": pruned_layers,
        "actual_sparsity": float(zero_weights / max(total_weights, 1)),
        "equivalence_passed": bool(np.max(np.abs(pt_probs - onnx_fp32_probs)) < 1e-4),
        "variants": {
            "pytorch_fp32": {
                "path": "models/credit_nn.pt",
                "size_kb": round(os.path.getsize(ckpt_path) / 1024.0, 2),
                **eval_variant(y_test, pt_probs, pt_probs),
            },
            "onnx_fp32": {
                "path": "models/credit_nn.onnx",
                "size_kb": round(os.path.getsize(onnx_fp32_path) / 1024.0, 2),
                **eval_variant(y_test, onnx_fp32_probs, pt_probs),
            },
            "onnx_int8": {
                "path": "models/credit_nn_int8.onnx",
                "size_kb": round(os.path.getsize(onnx_int8_path) / 1024.0, 2),
                **eval_variant(y_test, onnx_int8_probs, pt_probs),
            },
            "onnx_pruned": {
                "path": "models/credit_nn_pruned.onnx",
                "size_kb": round(os.path.getsize(onnx_pruned_path) / 1024.0, 2),
                **eval_variant(y_test, onnx_pruned_probs, pt_probs),
            },
        },
    }

    # Проверка сжатия размера
    pt_size = report["variants"]["pytorch_fp32"]["size_kb"]
    fp32_size = report["variants"]["onnx_fp32"]["size_kb"]
    int8_size = report["variants"]["onnx_int8"]["size_kb"]
    report["int8_compression_vs_onnx_fp32"] = round(fp32_size / max(int8_size, 1e-6), 2)
    report["int8_compression_vs_pt"] = round(pt_size / max(int8_size, 1e-6), 2)

    out_json = os.path.join(args.models_dir, "onnx_validation.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("ONNX validation summary:")
    for name, info in report["variants"].items():
        print(
            f"  {name:14s} | size={info['size_kb']:6.2f} KB | ROC-AUC={info['roc_auc']:.4f} "
            f"| F1={info['f1']:.4f} | max_diff={info['max_abs_diff_vs_pt']:.2e}"
        )
    print(f"Equivalence PyTorch vs ONNX FP32 passed: {report['equivalence_passed']}")
    print(f"INT8 compression vs ONNX FP32: {report['int8_compression_vs_onnx_fp32']}x")


if __name__ == "__main__":
    main()
