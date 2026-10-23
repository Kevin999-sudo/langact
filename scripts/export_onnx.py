"""Export BC policies to ONNX and benchmark CPU inference latency."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from langact.eval.policy_eval import load_policy


class ExportWrapper(nn.Module):
    """Deterministic action head for deployment."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, text, goal, prev_action):
        mean, _ = self.policy(obs, text, goal, prev_action)
        return mean.clamp(-1.0, 1.0)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def bench_torch(wrapper: ExportWrapper, inputs: tuple[torch.Tensor, ...], runs: int, warmup: int) -> tuple[float, float]:
    with torch.no_grad():
        for _ in range(warmup):
            wrapper(*inputs)
        times = []
        for _ in range(runs):
            start = time.perf_counter_ns()
            wrapper(*inputs)
            times.append((time.perf_counter_ns() - start) / 1e6)
    return percentile(times, 50), percentile(times, 95)


def bench_ort(session: ort.InferenceSession, feeds: dict[str, np.ndarray], runs: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        session.run(None, feeds)
    times = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        session.run(None, feeds)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return percentile(times, 50), percentile(times, 95)


def export_task(task: str, checkpoint_path: Path, out_dir: Path, runs: int) -> dict:
    policy, vocab, _, _, checkpoint = load_policy(checkpoint_path)
    policy.eval()
    wrapper = ExportWrapper(policy).eval()
    config = checkpoint["config"]
    obs_dim = config["obs_dim"]
    goal_dim = config.get("goal_dim", 0)
    prev_action_dim = config.get("prev_action_dim", 0)
    chunk_size = config.get("chunk_size", 1)
    action_dim = config["action_dim"]

    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    dummy_text = torch.zeros((1, vocab.size), dtype=torch.float32)
    dummy_goal = torch.zeros((1, goal_dim), dtype=torch.float32)
    dummy_prev = torch.zeros((1, prev_action_dim), dtype=torch.float32)
    inputs = (dummy_obs, dummy_text, dummy_goal, dummy_prev)

    onnx_path = out_dir / f"{task}_policy.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        inputs,
        onnx_path,
        input_names=["obs", "text", "goal", "prev_action"],
        output_names=["action"],
        dynamic_axes={
            "obs": {0: "batch"},
            "text": {0: "batch"},
            "goal": {0: "batch"},
            "prev_action": {0: "batch"},
            "action": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    feeds = {
        "obs": dummy_obs.numpy(),
        "text": dummy_text.numpy(),
        "goal": dummy_goal.numpy(),
        "prev_action": dummy_prev.numpy(),
    }
    with torch.no_grad():
        torch_out = wrapper(*inputs).numpy()
    ort_out = session.run(None, feeds)[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))

    torch_p50, torch_p95 = bench_torch(wrapper, inputs, runs=runs, warmup=50)
    ort_p50, ort_p95 = bench_ort(session, feeds, runs=runs, warmup=50)
    result = {
        "task": task,
        "checkpoint": str(checkpoint_path),
        "onnx": str(onnx_path),
        "params": int(sum(p.numel() for p in policy.parameters())),
        "model_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "obs_dim": obs_dim,
        "vocab_size": vocab.size,
        "goal_dim": goal_dim,
        "prev_action_dim": prev_action_dim,
        "chunk_size": chunk_size,
        "action_dim": action_dim,
        "torch_p50_ms": round(torch_p50, 4),
        "torch_p95_ms": round(torch_p95, 4),
        "ort_p50_ms": round(ort_p50, 4),
        "ort_p95_ms": round(ort_p95, 4),
        "max_abs_diff": max_diff,
        "runs": runs,
        "ort_threads": 1,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["reach", "push", "pick_place"])
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/onnx"))
    parser.add_argument("--results", type=Path, default=Path("results/deploy/benchmark.json"))
    parser.add_argument("--runs", type=int, default=500)
    args = parser.parse_args()

    torch.set_num_threads(1)
    results = {}
    for task in args.tasks:
        checkpoint = args.checkpoint_dir / f"{task}_bc.pt"
        if task == "push" and (args.checkpoint_dir / "push_dagger.pt").exists():
            checkpoint = args.checkpoint_dir / "push_dagger.pt"
        print(f"[{task}] exporting {checkpoint}")
        results[task] = export_task(task, checkpoint, args.out_dir, args.runs)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
