# -*- coding: utf-8 -*-
"""Нагрузочный benchmark инференса PyTorch FP32 vs ONNX (FP32, INT8, Pruned) на CPU."""

import argparse
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from src.models.nn_model import CreditScoringNN  # noqa: E402


def bench_callable(fn, warmup: int = 30, iterations: int = 200) -> dict:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
    }


def make_ort_session(onnx_path: str, intra_threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])


def render_charts(results: dict, out_png: str) -> None:
    variants = ["pytorch_fp32", "onnx_fp32", "onnx_int8", "onnx_pruned"]
    labels = ["PyTorch FP32", "ONNX FP32", "ONNX INT8", "ONNX Pruned"]
    colors = ["#4A5568", "#2B6CB0", "#2F855A", "#B7791F"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    fig.patch.set_facecolor("white")

    # 1. p50 latency for batch=1 (single-thread CPU)
    lat_b1 = [results["benchmarks"]["threads_1"]["batch_1"][v]["p50_ms"] for v in variants]
    bars1 = axes[0].bar(labels, lat_b1, color=colors)
    axes[0].set_title("Задержка p50 (batch=1, 1 поток)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("мс")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", rotation=18, labelsize=8.5)
    for b, val in zip(bars1, lat_b1):
        axes[0].text(
            b.get_x() + b.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8
        )

    # 2. Throughput for batch=256 (1 thread)
    thr_b256 = [
        results["benchmarks"]["threads_1"]["batch_256"][v]["throughput_rps"] for v in variants
    ]
    bars2 = axes[1].bar(labels, [x / 1000.0 for x in thr_b256], color=colors)
    axes[1].set_title("Throughput (batch=256, 1 поток)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("тыс. объектов / сек")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", rotation=18, labelsize=8.5)
    for b, val in zip(bars2, thr_b256):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            val / 1000.0,
            f"{val / 1000.0:.1f}k",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # 3. Model size in KB
    sizes = [results["sizes_kb"][v] for v in variants]
    bars3 = axes[2].bar(labels, sizes, color=colors)
    axes[2].set_title("Размер файла модели (КБ)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("КБ")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].tick_params(axis="x", rotation=18, labelsize=8.5)
    for b, val in zip(bars3, sizes):
        axes[2].text(
            b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8
        )

    fig.suptitle(
        "Сравнение инференса PyTorch FP32 и ONNX вариантов на CPU",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def write_markdown_report(results: dict, val_info: dict, out_md: str) -> None:
    env = results["environment"]
    lines = [
        "# Отчет по бенчмаркам инференса (Этап 1)",
        "",
        "Сравнение исходной модели PyTorch MLP (FP32) и оптимизированных ONNX-версий "
        "(FP32, динамическая квантизация INT8 и L1 pruning 30%) выполнено на локальном CPU.",
        "",
        f"- ОС и архитектура: {env['platform']}",
        f"- Логических ядер CPU: {env['cpu_count']}",
        f"- Python: {env['python']}",
        f"- PyTorch: {env['torch_version']}, ONNX Runtime: {env['ort_version']}",
        "- Примечание: локальный узел не имеет CUDA GPU; строка для GPU в таблице выбора "
        "инстанса приведена как аналитическая оценка для Yandex Cloud `gpu-standard-v2` (T4).",
        "",
        "## 1. Качество и размер моделей (валидация конвертации)",
        "",
        "| Вариант | Размер (КБ) | ROC-AUC | F1 (@0.5) | Max diff vs PyTorch |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in ["pytorch_fp32", "onnx_fp32", "onnx_int8", "onnx_pruned"]:
        info = val_info["variants"][v]
        lines.append(
            f"| `{v}` | {info['size_kb']:.2f} | {info['roc_auc']:.4f} | "
            f"{info['f1']:.4f} | {info['max_abs_diff_vs_pt']:.2e} |"
        )

    eq_text = "пройдена" if val_info["equivalence_passed"] else "не пройдена"
    int8_diff = val_info["variants"]["onnx_int8"]["max_abs_diff_vs_pt"]
    lines.extend(
        [
            "",
            f"- Проверка численной эквивалентности PyTorch FP32 и ONNX FP32 (порог 1e-4): "
            f"**{eq_text}**",
            f"- Сжатие ONNX INT8 относительно ONNX FP32: "
            f"**{val_info['int8_compression_vs_onnx_fp32']}x**",
            f"- Сжатие ONNX INT8 относительно PyTorch `.pt`: "
            f"**{val_info['int8_compression_vs_pt']}x**",
            f"- Фактическая разреженность весов (pruning): "
            f"**{val_info['actual_sparsity'] * 100:.1f}%**",
            f"- Ограничение динамической квантизации INT8: при близком ROC-AUC "
            f"максимальное точечное расхождение вероятности достигает `{int8_diff:.4f}`. "
            f"Для пограничных кредитных заявок перед полным переключением на `v2` "
            f"рекомендуется калибровка или A/B-проверка.",
            "",
            "## 2. Задержка и пропускная способность (1 поток CPU)",
            "",
            "| Batch | Модель | p50 (мс) | p95 (мс) | p99 (мс) | Throughput (объектов/с) |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for bs in [1, 16, 64, 256]:
        bkey = f"batch_{bs}"
        for v in ["pytorch_fp32", "onnx_fp32", "onnx_int8", "onnx_pruned"]:
            r = results["benchmarks"]["threads_1"][bkey][v]
            lines.append(
                f"| {bs} | `{v}` | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
                f"{r['p99_ms']:.3f} | {r['throughput_rps']:.0f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Сравнение 1 и 4 потоков CPU (batch=1 и batch=64)",
            "",
            "| Потоки | Batch | Модель | p50 (мс) | Throughput (объектов/с) |",
            "|---:|---:|---|---:|---:|",
        ]
    )
    for th in [1, 4]:
        for bs in [1, 64]:
            for v in ["onnx_fp32", "onnx_int8"]:
                r = results["benchmarks"][f"threads_{th}"][f"batch_{bs}"][v]
                lines.append(
                    f"| {th} | {bs} | `{v}` | {r['p50_ms']:.3f} | {r['throughput_rps']:.0f} |"
                )

    lines.extend(
        [
            "",
            "## 4. Рекомендации по ресурсам для промышленной среды (Yandex Cloud)",
            "",
            "| Профиль | Инстанс | Назначение | Обоснование |",
            "|---|---|---|---|",
            "| Основной online-скоринг (выбран) | CPU `standard-v2` (2-4 vCPU, 4-8 ГБ RAM) "
            "+ HPA 2..10 | Обслуживание ONNX FP32/INT8 через FastAPI "
            "| MLP < 20 тыс. параметров; задержка batch=1 ниже 1 мс, GPU избыточен по цене |",
            "| Batch-пересчет и обучение | CPU `standard-v2` (4 vCPU, 8 ГБ RAM, preemptible "
            "в staging) | Airflow DAG и пакетная оценка "
            "| Высокий throughput на batch=256 позволяет пересчитать сотни тысяч анкет за "
            "секунды |",
            "| GPU-профиль (аналитическая оценка) | GPU `gpu-standard-v2` (NVIDIA T4, "
            "scale 0..2) | Зарезервирован в Terraform для будущих тяжелых моделей "
            "| Для текущего MLP добавит накладные расходы PCIe; выгоден только для крупных NN |",
            "",
            "![Сравнение инференса](benchmark_charts.png)",
            "",
        ]
    )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Бенчмарк инференса PyTorch и ONNX")
    parser.add_argument("--models-dir", default=os.path.join(ROOT, "models"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.models_dir, "credit_nn.pt")
    onnx_fp32 = os.path.join(args.models_dir, "credit_nn.onnx")
    onnx_int8 = os.path.join(args.models_dir, "credit_nn_int8.onnx")
    onnx_pruned = os.path.join(args.models_dir, "credit_nn_pruned.onnx")
    val_path = os.path.join(args.models_dir, "onnx_validation.json")

    with open(val_path, "r", encoding="utf-8") as f:
        val_info = json.load(f)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    in_features = int(ckpt["in_features"])
    pt_model = CreditScoringNN(
        in_features=in_features,
        hidden_dims=tuple(ckpt.get("hidden_dims", (128, 64, 32))),
        dropout=float(ckpt.get("dropout", 0.2)),
    )
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()

    results = {
        "environment": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "torch_version": torch.__version__,
            "ort_version": ort.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "sizes_kb": {
            "pytorch_fp32": round(os.path.getsize(ckpt_path) / 1024.0, 2),
            "onnx_fp32": round(os.path.getsize(onnx_fp32) / 1024.0, 2),
            "onnx_int8": round(os.path.getsize(onnx_int8) / 1024.0, 2),
            "onnx_pruned": round(os.path.getsize(onnx_pruned) / 1024.0, 2),
        },
        "benchmarks": {},
    }

    rng = np.random.default_rng(42)
    for threads in [1, 4]:
        torch.set_num_threads(threads)
        sessions = {
            "onnx_fp32": make_ort_session(onnx_fp32, threads),
            "onnx_int8": make_ort_session(onnx_int8, threads),
            "onnx_pruned": make_ort_session(onnx_pruned, threads),
        }
        tkey = f"threads_{threads}"
        results["benchmarks"][tkey] = {}
        for bs in [1, 16, 64, 256]:
            x_np = rng.standard_normal((bs, in_features)).astype(np.float32)
            x_pt = torch.from_numpy(x_np)
            iters = 250 if bs <= 16 else 120
            bkey = f"batch_{bs}"
            results["benchmarks"][tkey][bkey] = {}

            with torch.no_grad():
                pt_stats = bench_callable(lambda: pt_model(x_pt), warmup=25, iterations=iters)
            pt_stats["throughput_rps"] = float(bs * 1000.0 / max(pt_stats["mean_ms"], 1e-6))
            results["benchmarks"][tkey][bkey]["pytorch_fp32"] = pt_stats

            for vname, sess in sessions.items():
                in_name = sess.get_inputs()[0].name
                o_stats = bench_callable(
                    lambda s=sess, n=in_name: s.run(None, {n: x_np}),
                    warmup=25,
                    iterations=iters,
                )
                o_stats["throughput_rps"] = float(bs * 1000.0 / max(o_stats["mean_ms"], 1e-6))
                results["benchmarks"][tkey][bkey][vname] = o_stats

    out_json = os.path.join(args.out_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    out_png = os.path.join(args.out_dir, "benchmark_charts.png")
    render_charts(results, out_png)

    out_md = os.path.join(args.out_dir, "benchmark_report.md")
    write_markdown_report(results, val_info, out_md)
    print(f"Benchmarks saved: {out_json}, {out_png}, {out_md}")


if __name__ == "__main__":
    main()
