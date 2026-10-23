"""Benchmark exported policies with OpenVINO on CPU, iGPU, and NPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import openvino as ov


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def static_inputs(model: ov.Model) -> tuple[dict[str, list[int]], list[np.ndarray]]:
    shapes: dict[str, list[int]] = {}
    arrays: list[np.ndarray] = []
    for item in model.inputs:
        dims = [1 if dim.is_dynamic else int(dim.get_length()) for dim in item.partial_shape]
        name = item.any_name
        shapes[name] = dims
        arrays.append(np.zeros(dims, dtype=np.float32))
    model.reshape(shapes)
    return shapes, arrays


def bench_ov(compiled, feeds: dict[str, np.ndarray], runs: int, warmup: int = 50) -> tuple[float, float, np.ndarray]:
    for _ in range(warmup):
        compiled(feeds)
    times = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        result = compiled(feeds)
        times.append((time.perf_counter_ns() - start) / 1e6)
    output = list(result.values())[0]
    return percentile(times, 50), percentile(times, 95), np.asarray(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--onnx-dir", type=Path, default=Path("checkpoints/onnx"))
    parser.add_argument("--ir-dir", type=Path, default=Path("checkpoints/openvino"))
    parser.add_argument("--results", type=Path, default=Path("results/deploy/openvino_benchmark.json"))
    parser.add_argument("--devices", nargs="+", default=["CPU", "GPU", "NPU"])
    parser.add_argument("--runs", type=int, default=500)
    args = parser.parse_args()

    core = ov.Core()
    available = set(core.available_devices)
    print(f"OpenVINO {ov.__version__} devices={sorted(available)}")
    args.ir_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for task in args.tasks:
        onnx_path = args.onnx_dir / f"{task}_policy.onnx"
        model = core.read_model(str(onnx_path))
        shapes, input_arrays = static_inputs(model)
        feeds = {name: arr for name, arr in zip(shapes, input_arrays)}

        # ONNX Runtime reference output for parity checking.
        ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_feeds = {
            item.name: np.zeros(
                tuple(dim if isinstance(dim, int) else 1 for dim in item.shape),
                dtype=np.float32,
            )
            for item in ort_session.get_inputs()
        }
        ref_output = ort_session.run(None, ort_feeds)[0]

        xml_path = args.ir_dir / f"{task}_policy.xml"
        ov.save_model(model, str(xml_path))
        ir_size = xml_path.stat().st_size + xml_path.with_suffix(".bin").stat().st_size
        task_result = {
            "task": task,
            "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
            "ir_size_mb": round(ir_size / (1024 * 1024), 3),
            "input_shapes": shapes,
            "devices": {},
        }
        for device in args.devices:
            if device not in available:
                task_result["devices"][device] = {"error": "device not available"}
                continue
            try:
                compiled = core.compile_model(model, device)
                p50, p95, output = bench_ov(compiled, feeds, args.runs)
                task_result["devices"][device] = {
                    "p50_ms": round(p50, 4),
                    "p95_ms": round(p95, 4),
                    "max_abs_diff_vs_ort_fp32": float(np.max(np.abs(np.asarray(output) - ref_output))),
                }
            except Exception as exc:
                task_result["devices"][device] = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(task_result, ensure_ascii=False, indent=2))
        results[task] = task_result

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
