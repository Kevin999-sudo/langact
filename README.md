# LangAct Local

Local-first language-conditioned manipulation policies with post-training.

## What this is

Train a lightweight language-conditioned policy on three MuJoCo Fetch tasks, then improve it with DAgger and rejection-sampling fine-tuning (RFT). The policy never sees `desired_goal`; the goal is provided only through the instruction text.

Stage 1 (local, 3-4 weeks):

- FetchReach (sanity), FetchPush (sanity), FetchPickAndPlace (main task)
- 100+ scripted demonstrations per task
- Language-conditioned BC with a Gaussian policy head
- DAgger / RFT post-training
- Seen / unseen paraphrase / unseen composition instruction splits
- ONNX export + CPU latency benchmark

Stage 1.5 (after v1, optional): ACT-style action chunking, diffusion-style policy, ROS2 wrapper, Chinese-instruction ablation.

Stage 2 (cloud, later): image-based ACT/DP, SmolVLA teacher, reliability-gated distillation.

Internal planning notes are kept local and intentionally not published.

## Goal-mask invariant

Gymnasium-Robotics Fetch observations are dictionaries containing `observation`, `achieved_goal`, and `desired_goal`. `FetchGoalMaskWrapper` exposes only the flat `observation` vector to the policy and stores the goal for the evaluator. This is required for the language-grounding experiment: the policy must infer the target from the instruction, not read the goal coordinates.

Fetch **v4** is the MuJoCo backend used here (`FetchReach-v4`, etc.); the legacy v1 environments require `mujoco_py` and are intentionally not used. Importing `gymnasium_robotics` may print an Adroit-v1 warning; it is unrelated to Fetch v4.

## Quickstart

```bash
cd D:/projects/langact-local
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/smoke_test.py
.venv/Scripts/python.exe -m pytest
```

## Repository layout

```text
configs/                 task and training configs
src/langact/envs/        Fetch env wrappers, language templates, perturbations
src/langact/data/        demonstration collection and datasets
src/langact/policies/    language-conditioned policies
src/langact/posttrain/   DAgger and RFT
src/langact/eval/        rollout, instruction splits, metrics
src/langact/deploy/      ONNX export and policy server
scripts/                 smoke test and training entry points
tests/                   unit tests
```

## Current milestone (2026-10-22)

The first end-to-end local pipeline is working across all three Fetch v4 tasks:

- Reach/PickAndPlace: 200 scripted demonstrations per task (25 per relation); Push: 400 (50 per relation after refinement).
- Discrete global goal grid; the policy is trained with a language-derived goal vector and the previous action.
- BC policies: Gaussian head, goal mask; Reach/PickAndPlace 100 epochs, Push 200 epochs with hidden 512.
- Shared compositional parser: instruction → depth (front/center/back) + horizontal (left/center/right) → relation → task-specific goal. It is trained across all three tasks.
- Held-out relation: `back-right` (both component words are seen, the combination is not).

Fresh-seed evaluation (new seeds, trivial starts skipped):

| Task | Episodes | Success | Parser |
|---|---:|---:|---:|
| FetchReach | 240 | **240/240 = 100%** | 100% |
| FetchPush (BC) | 240 | **210/240 = 87.5%** | 100% |
| FetchPush (BC + DAgger) | 240 | **213/240 = 88.8%** | 100% |
| FetchPush held-out `back-right` (BC → DAgger) | 30 | **18/30 → 23/30 = 76.7%** | 100% |
| FetchPickAndPlace | 400 | **368/400 = 92.0%** | 100% |
| PickAndPlace held-out `back-right` | 50 | **49/50 = 98.0%** | 100% |
| PickAndPlace `back-right`, language goal zeroed | 50 | **7/50 = 14.0%** | 100% |

The shared parser was correct on all 75 held-out (`back-right`) episodes across the three tasks. The no-goal ablation is the key control: removing the language-derived goal collapses PickAndPlace success from 98% to 14%, while the instruction is still parsed correctly. This supports the claim that the policy is using the instruction-derived goal rather than memorizing a trajectory.

Demo: [report/demo.gif](report/demo.gif) shows `left`, `front`, and held-out `back-right` instructions in the same PickAndPlace scene.

Report: [report/REPORT.md](report/REPORT.md) · [report/REPORT.pdf](report/REPORT.pdf) · [one-page summary](report/ONE_PAGER.pdf) (methods, results, ablations, failure analysis, limitations).

### ONNX deployment benchmark

Exported policies to ONNX and measured CPU inference (batch 1, ONNX Runtime CPU, 1 thread, 500 runs). Numbers are policy inference only; the MuJoCo environment and parser are excluded.

| Task | Params | ONNX size | ORT p50 | ORT p95 |
|---|---:|---:|---:|---:|
| Reach | 89.8k | 0.343 MB | **0.0217 ms** | **0.0345 ms** |
| Push (DAgger) | 317.9k | 1.209 MB | **0.0340 ms** | **0.0415 ms** |
| PickAndPlace | 93.8k | 0.358 MB | **0.0220 ms** | **0.0347 ms** |

PyTorch vs ONNX max absolute difference is below `1e-7` for all three tasks. Reproduce:

```bash
.venv/Scripts/python.exe scripts/export_onnx.py --runs 500
```

Results: [results/deploy/benchmark.json](results/deploy/benchmark.json). This is a CPU/ONNX benchmark, not a real edge-device or ROS2 measurement.

Reproduce:

```bash
.venv/Scripts/python.exe -m langact.data.collect_demos --episodes-per-relation 25 --max-steps 120 --overwrite
.venv/Scripts/python.exe scripts/train_language_policy.py --task reach --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe -m langact.data.collect_demos --tasks push --episodes-per-relation 50 --max-steps 120 --overwrite
.venv/Scripts/python.exe scripts/train_language_policy.py --task push --epochs 200 --chunk-size 1 --hidden-dim 512 --eval-test
.venv/Scripts/python.exe scripts/train_language_policy.py --task pick_place --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe scripts/train_shared_relation_parser.py --epochs 300 --hidden-dim 128
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results_reach
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results_push
.venv/Scripts/python.exe scripts/train_dagger.py --task push --expert push --checkpoint checkpoints/push_bc.pt --epochs 50 --rollouts-per-relation 5 --max-steps 120 --eval-test
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results_push_dagger
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --relations back-right --episodes-per-relation 50 --no-goal --out results_no_goal
.venv/Scripts/python.exe scripts/render_demo.py --relations left front back-right --out report/demo.gif
```

## Next

- Push DAgger is now adapted and improves held-out `back-right` from 60.0% to 76.7%; overall 87.5% → 88.8%. The remaining Push failures are contact-rich cases.
- Next: run the same DAgger adaptation for PickAndPlace, or focus on a polished demo/report.
- 2-minute demo video and 4-6 page report (report already drafted at `report/REPORT.md`).
- ONNX CPU benchmark is done; Stage 1.5 ACT-style/diffusion-style/ROS2 remain optional.

## Boundaries

No real robot, no sim2real claims, no from-scratch VLA training. Stage 2 modules require a cloud GPU and are not part of the local core.
