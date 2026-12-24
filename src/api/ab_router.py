# -*- coding: utf-8 -*-
"""A/B-маршрутизатор между версиями модели (v1 ONNX FP32, v2 ONNX INT8, gb)."""

import hashlib
import random
import threading
from typing import Dict, List, Optional, Tuple


class ABRouter:
    """Потокобезопасный роутер трафика с учетом весов и явного override."""

    def __init__(
        self,
        default_version: str = "v1",
        v2_weight: float = 0.2,
        mode: str = "weighted",
        seed: Optional[int] = None,
    ):
        self.default_version = default_version
        self.v2_weight = max(0.0, min(1.0, float(v2_weight)))
        self.mode = mode
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._stats: Dict[str, Dict[str, float]] = {}

    def select_version(
        self,
        available_versions: List[str],
        override: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> Tuple[str, str]:
        if override and override in available_versions:
            return override, "override"

        if not available_versions:
            return "none", "unavailable"

        # Если доступны обе ONNX-версии v1 и v2, выполняем A/B-разделение
        if "v1" in available_versions and "v2" in available_versions:
            if client_id:
                digest = hashlib.sha256(client_id.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") / float(2**32)
                return ("v2" if bucket < self.v2_weight else "v1"), "ab_hash"
            with self._lock:
                draw = self._rng.random()
            return ("v2" if draw < self.v2_weight else "v1"), "ab_weighted"

        if self.default_version in available_versions:
            return self.default_version, "default"
        return available_versions[0], "fallback"

    def record(self, version: str, probability: float, latency_ms: float) -> None:
        with self._lock:
            entry = self._stats.setdefault(
                version,
                {"requests": 0, "sum_prob": 0.0, "sum_latency_ms": 0.0, "defaults": 0},
            )
            entry["requests"] += 1
            entry["sum_prob"] += float(probability)
            entry["sum_latency_ms"] += float(latency_ms)
            if probability >= 0.5:
                entry["defaults"] += 1

    def get_stats(self) -> dict:
        with self._lock:
            total = sum(v["requests"] for v in self._stats.values())
            versions_out = {}
            for ver, entry in self._stats.items():
                n = max(int(entry["requests"]), 1)
                versions_out[ver] = {
                    "requests": int(entry["requests"]),
                    "share": round(entry["requests"] / max(total, 1), 4),
                    "mean_probability": round(entry["sum_prob"] / n, 4),
                    "default_rate": round(entry["defaults"] / n, 4),
                    "mean_latency_ms": round(entry["sum_latency_ms"] / n, 4),
                }
            return {
                "total_requests": int(total),
                "configured_v2_weight": self.v2_weight,
                "default_version": self.default_version,
                "versions": versions_out,
            }
