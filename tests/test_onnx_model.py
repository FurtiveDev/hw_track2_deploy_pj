# -*- coding: utf-8 -*-
"""Тесты ONNX-экспорта, валидации графа, квантизации INT8 и pruning."""

import json
import os

import onnx
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")


def test_onnx_models_exist_and_valid():
    for fname in ("credit_nn.onnx", "credit_nn_int8.onnx", "credit_nn_pruned.onnx"):
        path = os.path.join(MODELS_DIR, fname)
        assert os.path.isfile(path), f"Missing {path}"
        model = onnx.load(path)
        onnx.checker.check_model(model)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        assert len(sess.get_inputs()) == 1
        assert len(sess.get_outputs()) == 1


def test_onnx_validation_metrics():
    val_path = os.path.join(MODELS_DIR, "onnx_validation.json")
    assert os.path.isfile(val_path)
    with open(val_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    assert info["equivalence_passed"] is True
    assert info["variants"]["onnx_fp32"]["max_abs_diff_vs_pt"] < 1e-4
    assert info["variants"]["onnx_int8"]["size_kb"] < info["variants"]["onnx_fp32"]["size_kb"]
    assert info["int8_compression_vs_onnx_fp32"] >= 1.5
    assert info["actual_sparsity"] >= 0.25
    for name in ("pytorch_fp32", "onnx_fp32", "onnx_int8", "onnx_pruned"):
        assert info["variants"][name]["roc_auc"] >= 0.75
