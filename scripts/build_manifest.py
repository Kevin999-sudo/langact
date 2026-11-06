"""Build results/manifest.json: every published number mapped to its evidence file."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EVIDENCE: dict[str, dict] = {
    "results/reach/reach_fresh_eval.json": {
        "claim": "FetchReach BC, fresh-seed success",
        "command": (
            "scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 30 --out results/reach"
        ),
        "cited_by": ["README.md", "report/REPORT.md", "report/ONE_PAGER.md"],
    },
    "results/push_bc/push_fresh_eval.json": {
        "claim": "FetchPush BC, fresh-seed success",
        "command": (
            "scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_bc.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 30 --out results/push_bc"
        ),
        "cited_by": ["README.md", "report/REPORT.md", "report/ONE_PAGER.md"],
    },
    "results/push_dagger/push_fresh_eval.json": {
        "claim": "FetchPush BC + DAgger, fresh-seed success",
        "command": (
            "scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 30 --out results/push_dagger"
        ),
        "cited_by": ["README.md", "report/REPORT.md", "report/ONE_PAGER.md"],
        "compare_to": "results/push_bc/push_fresh_eval.json",
    },
    "results/pick_place/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC, fresh-seed success",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --out results/pick_place"
        ),
        "cited_by": ["README.md", "report/REPORT.md", "report/ONE_PAGER.md"],
    },
    "results/pick_place_no_goal/pick_place_fresh_eval.json": {
        "claim": "Goal ablation: language-derived goal vector zeroed",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --relations back-right "
            "--episodes-per-relation 50 --no-goal --out results/pick_place_no_goal"
        ),
        "cited_by": ["README.md", "report/REPORT.md", "report/ONE_PAGER.md"],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/pick_place_dagger/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC + DAgger under nominal dynamics",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_dagger.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --out results/pick_place_dagger"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/pick_place_rft/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC + RFT under nominal dynamics",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_rft.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --out results/pick_place_rft"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/pick_place_bc_moderate/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC under moderate perturbation",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --perturbation moderate --out results/pick_place_bc_moderate"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/pick_place_rft_moderate/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC + RFT under moderate perturbation",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_rft.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --perturbation moderate --out results/pick_place_rft_moderate"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place_bc_moderate/pick_place_fresh_eval.json",
    },
    "results/pick_place_dagger_moderate/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC + DAgger under moderate perturbation",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_dagger.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --perturbation moderate --out results/pick_place_dagger_moderate"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place_bc_moderate/pick_place_fresh_eval.json",
    },
    "results/pick_place_rft4_control/pick_place_fresh_eval.json": {
        "claim": "Round-matched control: BC + RFT for 4 rounds, no DAgger (reproduction command uses the current --tag CLI)",
        "command": (
            "scripts/train_rft.py --task pick_place --checkpoint checkpoints/pick_place_bc.pt --rounds 4 "
            "--samples-per-instruction 12 --epochs 20 --max-steps 150 --out checkpoints "
            "--tag pick_place_rft4; scripts/evaluate_fresh.py --task pick_place "
            "--policy-checkpoint checkpoints/pick_place_rft4.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --out results/pick_place_rft4_control"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/pick_place_dagger_rft/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC + DAgger + RFT under nominal dynamics",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place "
            "--policy-checkpoint checkpoints/dagger_rft/pick_place_rft.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --out results/pick_place_dagger_rft"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/pick_place_dagger_rft_moderate/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace BC + DAgger + RFT under moderate perturbation",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place "
            "--policy-checkpoint checkpoints/dagger_rft/pick_place_rft.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --perturbation moderate --out results/pick_place_dagger_rft_moderate"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place_bc_moderate/pick_place_fresh_eval.json",
    },
    "results/expert_pick_place_phase/pick_place_expert_eval.json": {
        "claim": "Reactive scripted expert ceiling on the fresh-seed protocol (DAgger teacher)",
        "command": (
            "scripts/eval_reactive_expert.py --expert phase --episodes-per-relation 50 "
            "--out results/expert_pick_place_phase"
        ),
        "cited_by": [],
    },
    "results/expert_pick_place_phase_moderate/pick_place_expert_eval.json": {
        "claim": "Reactive scripted expert under moderate perturbation",
        "command": (
            "scripts/eval_reactive_expert.py --expert phase --episodes-per-relation 50 "
            "--perturbation moderate --out results/expert_pick_place_phase_moderate"
        ),
        "cited_by": [],
        "compare_to": "results/pick_place_bc_moderate/pick_place_fresh_eval.json",
    },
    "results/int8_reach/reach_fresh_eval.json": {
        "claim": "FetchReach INT8 ONNX success",
        "command": (
            "scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt "
            "--onnx-model checkpoints/onnx/reach_policy_int8.onnx "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 30 --out results/int8_reach"
        ),
        "cited_by": ["README.md"],
        "compare_to": "results/reach/reach_fresh_eval.json",
    },
    "results/int8_push/push_fresh_eval.json": {
        "claim": "FetchPush INT8 ONNX success",
        "command": (
            "scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt "
            "--onnx-model checkpoints/onnx/push_policy_int8.onnx "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 30 --out results/int8_push"
        ),
        "cited_by": ["README.md"],
        "compare_to": "results/push_dagger/push_fresh_eval.json",
    },
    "results/int8_pick_place/pick_place_fresh_eval.json": {
        "claim": "FetchPickAndPlace INT8 ONNX success",
        "command": (
            "scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt "
            "--onnx-model checkpoints/onnx/pick_place_policy_int8.onnx "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 50 --out results/int8_pick_place"
        ),
        "cited_by": ["README.md"],
        "compare_to": "results/pick_place/pick_place_fresh_eval.json",
    },
    "results/act_chunk1_hist4_nll/pick_place_fresh_eval.json": {
        "claim": "ACT-style chunk1 history4 NLL, fresh-seed PickAndPlace success",
        "command": (
            "scripts/train_act.py --task pick_place --epochs 100 --chunk-size 1 --history-length 4 "
            "--d-model 128 --nhead 4 --num-encoder-layers 2 --num-decoder-layers 2 "
            "--dim-feedforward 256 --lr 0.0003 --loss nll --out checkpoints/experimental/act_chunk1_hist4_nll --seed 0; "
            "cp checkpoints/experimental/act_chunk1_hist4_nll/pick_place_act.pt checkpoints/pick_place_act_chunk1_hist4.pt; "
            "scripts/evaluate_fresh.py --task pick_place "
            "--policy-checkpoint checkpoints/pick_place_act_chunk1_hist4.pt "
            "--parser-checkpoint checkpoints/shared_relation_parser.pt "
            "--episodes-per-relation 100 --out results/act_chunk1_hist4_nll"
        ),
        "cited_by": ["report/REPORT.md"],
        "compare_to": "results/g_s0_bc/pick_place_fresh_eval.json",
    },
    "results/ros2/closed_loop_result.json": {
        "claim": "ROS2 + ONNX closed loop on FetchPickAndPlace back-right, 50 episodes",
        "command": (
            "ros2_ws/setup_wsl.sh; cd ~/langact_ros_ws; source /opt/ros/jazzy/setup.bash; "
            "source install/setup.bash; ros2 run langact_onnx_policy policy_node & "
            "ros2 run langact_onnx_policy env_node --ros-args --params-file /tmp/ros_50_params.yaml"
        ),
        "cited_by": ["README.md", "report/REPORT.md"],
    },
    "results/deploy/benchmark.json": {
        "claim": "ONNX Runtime CPU FP32 latency and numerical parity",
        "command": "scripts/export_onnx.py --runs 500",
        "cited_by": ["README.md", "report/REPORT.md", "report/ONE_PAGER.md"],
    },
    "results/deploy/quant_benchmark.json": {
        "claim": "Dynamic INT8 size and latency benchmark",
        "command": "scripts/quantize_onnx.py --runs 500",
        "cited_by": ["README.md"],
    },
    "results/deploy/openvino_benchmark.json": {
        "claim": "OpenVINO CPU / iGPU / NPU latency benchmark",
        "command": "scripts/benchmark_openvino.py --runs 500",
        "cited_by": ["README.md"],
    },
    "results/pick_place/pick_place_train_eval.json": {
        "claim": "Earlier in-training evaluation (superseded by fresh-seed protocol)",
        "command": "scripts/evaluate_policy.py",
        "cited_by": [],
    },
    "results/pick_place/pick_place_language_pipeline_eval.json": {
        "claim": "Earlier demo-seed pipeline evaluation (superseded by fresh-seed protocol)",
        "command": "scripts/evaluate_language_pipeline.py",
        "cited_by": [],
    },
}

HELD_OUT_RELATION = "back-right"
BOOTSTRAP_ROUNDS = 20_000
BOOTSTRAP_SEED = 0


def paired_comparison(
    target: dict, reference: dict, *, rounds: int = BOOTSTRAP_ROUNDS
) -> dict:
    """Paired comparison over episodes that share (relation, seed).

    Both policies start from the same initial states, so pairing removes
    start-state variance and is more powerful than comparing marginal intervals.
    """
    shared = sorted(set(target) & set(reference))
    if not shared:
        return {"paired_episodes": 0, "note": "no shared (relation, seed) episodes"}
    deltas = np.array([target[key] - reference[key] for key in shared], dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, deltas.size, size=(rounds, deltas.size))
    rates = deltas[samples].mean(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return {
        "paired_episodes": int(deltas.size),
        "delta_success_rate": round(float(deltas.mean()), 4),
        "delta_ci95": [round(float(low), 4), round(float(high), 4)],
        "target_only_wins": int(np.sum(deltas > 0)),
        "reference_only_wins": int(np.sum(deltas < 0)),
        "interval_excludes_zero": bool(low > 0 or high < 0),
    }


def success_vector(payload: dict) -> dict:
    return {
        (entry["relation"], int(entry["seed"])): float(bool(entry["success"]))
        for entry in payload["results"]
    }


def bootstrap_ci(successes: np.ndarray, rounds: int = BOOTSTRAP_ROUNDS) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = successes.size
    if n == 0:
        return (float("nan"), float("nan"))
    samples = rng.integers(0, n, size=(rounds, n))
    rates = successes[samples].mean(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return (round(float(low), 4), round(float(high), 4))


def summarize_eval(payload: dict) -> dict:
    episodes = list(payload["results"])
    summary = payload.get("summary", {})
    successes = np.array([bool(entry["success"]) for entry in episodes], dtype=np.float64)
    held = [entry for entry in episodes if entry["relation"] == HELD_OUT_RELATION]
    held_success = np.array([bool(entry["success"]) for entry in held], dtype=np.float64)
    have_predictions = all("predicted_relation" in entry for entry in episodes)
    parser_accuracy = None
    parser_ci = None
    if have_predictions:
        parsed = np.array(
            [entry["relation"] == entry["predicted_relation"] for entry in episodes],
            dtype=np.float64,
        )
        parser_accuracy = round(float(parsed.mean()), 4)
        parser_ci = bootstrap_ci(parsed)
    return {
        "episodes": int(successes.size),
        "successes": int(successes.sum()),
        "success_rate": round(float(successes.mean()), 4) if successes.size else None,
        "success_ci95": bootstrap_ci(successes),
        "parser_accuracy": parser_accuracy,
        "parser_accuracy_ci95": parser_ci,
        "parser_accuracy_reported": summary.get("parser_accuracy"),
        "no_goal_ablation": bool(summary.get("no_goal_ablation", False)),
        "perturbation": summary.get("perturbation", "nominal"),
        "held_out_relation": HELD_OUT_RELATION,
        "held_out_episodes": int(held_success.size),
        "held_out_successes": int(held_success.sum()),
        "held_out_success_rate": (
            round(float(held_success.mean()), 4) if held_success.size else None
        ),
        "held_out_success_ci95": bootstrap_ci(held_success) if held_success.size else None,
        "trivial_starts": int(np.sum([entry.get("steps", 0) <= 1 for entry in episodes])),
    }


def summarize_deploy(payload: dict) -> dict:
    rows = {}
    for task, entry in payload.items():
        row = {
            key: value
            for key, value in entry.items()
            if key
            in {
                "params",
                "model_size_mb",
                "ort_p50_ms",
                "ort_p95_ms",
                "torch_p50_ms",
                "max_abs_diff",
                "runs",
                "int8_size_mb",
                "int8_p50_ms",
                "int8_p95_ms",
                "fp32_p50_ms",
                "devices",
            }
        }
        if "devices" in entry and isinstance(entry["devices"], dict):
            row["devices"] = {
                device: {
                    key: value
                    for key, value in stats.items()
                    if key in {"p50_ms", "p95_ms", "size_mb", "max_abs_diff"}
                }
                for device, stats in entry["devices"].items()
            }
        rows[task] = row
    return rows


def package_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for module in ("numpy", "torch", "gymnasium", "gymnasium_robotics", "mujoco", "onnxruntime", "openvino"):
        try:
            pkg = __import__(module)
        except Exception:
            continue
        versions[module] = getattr(pkg, "__version__", "unknown")
    return versions


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def demo_counts() -> dict:
    rows = {}
    for path in sorted((ROOT / "data" / "demos").glob("*/metadata.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        rows[info["task"]] = {
            "episodes": info["episodes"],
            "episodes_per_relation": info["episodes_per_relation"],
            "seed": info["seed"],
            "created_at": info["created_at"],
        }
    return rows


def describe_auto(rel_path: str) -> tuple[str, str | None]:
    """Label an evidence file that is not hand-curated, and pick its pairing reference."""
    parts = rel_path.split("/")
    name = parts[-2]
    if name.startswith("g_s"):
        body = name[3:]
        perturbation = "moderate" if body.endswith("_mod") else "nominal"
        if perturbation == "moderate":
            body = body[:-4]
        seed, _, config = body.partition("_")
        cell = f"grid cell seed {seed}, configuration {config or 'bc'}, {perturbation} dynamics"
        reference = f"results/g_s{seed}_bc{'_mod' if perturbation == 'moderate' else ''}/pick_place_fresh_eval.json"
        return cell, (None if config == "bc" else reference)
    return f"hyper-parameter selection run {name}, train-relation validation only", None


def auto_entries(curated: set[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted((ROOT / "results").rglob("*.json")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in curated or path.name == "manifest.json" or "deploy" in path.parts:
            continue
        if not path.name.endswith("_eval.json"):
            continue
        claim, reference = describe_auto(rel)
        found[rel] = {
            "claim": claim,
            "command": "see recorded_invocation",
            "cited_by": [],
            **({"compare_to": reference} if reference else {}),
        }
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "results" / "manifest.json"))
    args = parser.parse_args()

    evidence = dict(EVIDENCE)
    evidence.update(auto_entries(set(EVIDENCE)))

    entries = []
    vectors: dict[str, dict] = {}
    missing = []
    for rel_path, meta in evidence.items():
        path = ROOT / rel_path
        if not path.exists():
            missing.append(rel_path)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        kind = "deploy" if "deploy" in path.parts else "eval"
        if kind == "eval":
            vectors[rel_path] = success_vector(payload)
        entry = {
            "file": rel_path.replace("\\", "/"),
            "kind": kind,
            "claim": meta["claim"],
            "command": meta["command"],
            "cited_by": meta["cited_by"],
            "recorded_invocation": payload.get("protocol"),
            "metrics": summarize_deploy(payload) if kind == "deploy" else summarize_eval(payload),
        }
        if kind == "eval" and meta.get("compare_to"):
            entry["paired_vs_reference"] = {"reference_file": meta["compare_to"]}
        entries.append(entry)

    for entry in entries:
        comparison = entry.get("paired_vs_reference")
        if not comparison:
            continue
        reference = comparison["reference_file"]
        if reference not in vectors:
            comparison["note"] = "reference file unavailable"
            continue
        comparison.update(paired_comparison(vectors[entry["file"]], vectors[reference]))

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "command_note": (
            "command is the documented reproduction command; the eval JSON payload does not "
            "embed its own invocation, so re-run the command to confirm the numbers."
        ),
        "environment": package_versions(),
        "held_out_relation": HELD_OUT_RELATION,
        "bootstrap": {"rounds": BOOTSTRAP_ROUNDS, "seed": BOOTSTRAP_SEED, "interval": "percentile 2.5/97.5"},
        "demonstrations": demo_counts(),
        "entries": entries,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(entries)} evidence entries)")
    if missing:
        print("MISSING EVIDENCE:")
        for rel_path in missing:
            print(f"  {rel_path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
