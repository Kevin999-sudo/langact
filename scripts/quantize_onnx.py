"""Dynamic INT8 quantization and FP32/INT8 benchmark for exported policies."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def make_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def bench(session: ort.InferenceSession, feeds: dict[str, np.ndarray], runs: int, warmup: int = 50) -> tuple[float, float]:
    for _ in range(warmup):
        session.run(None, feeds)
    times = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        session.run(None, feeds)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return percentile(times, 50), percentile(times, 95)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--onnx-dir", type=Path, default=Path("checkpoints/onnx"))
    parser.add_argument("--results", type=Path, default=Path("results/deploy/quant_benchmark.json"))
    parser.add_argument("--runs", type=int, default=500)
    args = parser.parse_args()

    results = {}
    for task in args.tasks:
        fp32 = args.onnx_dir / f"{task}_policy.onnx"
        int8 = args.onnx_dir / f"{task}_policy_int8.onnx"
        if not fp32.exists():
            raise FileNotFoundError(fp32)
        quantize_dynamic(
            model_input=str(fp32),
            model_output=str(int8),
            weight_type=QuantType.QInt8,
            per_channel=False,
            reduce_range=False,
        )
        fp32_session = make_session(fp32)
        int8_session = make_session(int8)
        def concrete_shape(shape):
            return tuple(dim if isinstance(dim, int) else 1 for dim in shape)

        fp32_inputs = {
            item.name: np.zeros(concrete_shape(item.shape), dtype=np.float32)
            for item in fp32_session.get_inputs()
        }
        int8_inputs = {
            item.name: np.zeros(concrete_shape(item.shape), dtype=np.float32)
            for item in int8_session.get_inputs()
        }
        fp32_out = fp32_session.run(None, fp32_inputs)[0]
        int8_out = int8_session.run(None, int8_inputs)[0]
        max_diff = float(np.max(np.abs(fp32_out - int8_out)))
        fp32_p50, fp32_p95 = bench(fp32_session, fp32_inputs, args.runs)
        int8_p50, int8_p95 = bench(int8_session, int8_inputs, args.runs)
        result = {
            "task": task,
            "fp32_onnx": str(fp32),
            "int8_onnx": str(int8),
            "fp32_size_mb": round(fp32.stat().st_size / (1024 * 1024), 3),
            "int8_size_mb": round(int8.stat().st_size / (1024 * 1024), 3),
            "fp32_p50_ms": round(fp32_p50, 4),
            "fp32_p95_ms": round(fp32_p95, 4),
            "int8_p50_ms": round(int8_p50, 4),
            "int8_p95_ms": round(int8_p95, 4),
            "max_abs_diff": max_diff,
            "runs": args.runs,
            "ort_threads": 1,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        results[task] = result

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
