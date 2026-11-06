# LangAct Local

State-only language-conditioned manipulation on MuJoCo Fetch, trained and measured entirely on a laptop CPU, with every published number recomputable from the committed result files.

## What the evidence says

Three tasks (`FetchReach`, `FetchPush`, `FetchPickAndPlace`), eight discrete spatial relations, 200-400 scripted demonstrations per task, 90k-320k-parameter Gaussian policies, CPU-only training. Method comparisons are **paired** — same evaluation seeds, bootstrap 95% intervals over shared episodes — because comparing marginal intervals would hide effects this study can actually resolve. `report/REPORT.md` carries the full treatment.

![LangAct architecture](report/architecture.png)

- **The instruction is the only source of the goal, and the policy really uses it.** `desired_goal`/`achieved_goal` are masked out of the observation and the goal reaches the policy only through a compositional parser. Zeroing that language-derived goal on the *held-out* relation collapses PickAndPlace from 98.0% (49/50) to 14.0% (7/50) while the parser stays correct on all 50 episodes — disjoint intervals.
- **Unseen spatial composition works.** `back-right` is never trained as a pair although both of its component words appear in training. In the 3-seed PickAndPlace grid, BC reaches 290/300 = 96.7% on the held-out relation and BC + DAgger + RFT reaches 296/300 = 98.7%, with 100% parser accuracy in both cases.
- **Post-training is not a free win, and the negative results stay in the repo.** DAgger alone is mixed: paired deltas vs BC are +0.0 / −4.8 / +4.2 pp across seeds 0/1/2, and its moderate-perturbation deltas are all negative. The replicated positive result is the **DAgger→RFT ordering**: nominal paired deltas are +4.5 / +9.6 / +4.1 pp, all intervals excluding zero; moderate deltas are +28.5 / +38.1 / +8.2 pp, also excluding zero. RFT alone does **not** replicate as a robustness mechanism: +11.0 / +7.2 / −3.2 pp.
- **Deployment figures are measurements, not adjectives.** ONNX Runtime CPU p50 is 0.022-0.034 ms; dynamic INT8 is ~3.5× smaller but measurably worse on one Reach direction (−5.0 pp [−7.9, −2.5]); OpenVINO on iGPU and NPU is **slower** than CPU at this model size.
- **ROS2 + ONNX closed loop runs in WSL2.** A minimal FetchPickAndPlace `back-right` loop scored **47/50 = 94%** with observation→action latency p50 **10.74 ms**. This is simulation integration, not real-robot deployment.
- **ACT-style action chunking is implemented and measured, but it does not beat BC here.** The chunk-length curve is clear: `chunk=1 + history=4` reaches 79.6% on the full 800-episode seed-0 protocol, while `chunk=2/4/8/16` drops to 60/22.5/10/0% in the 10-per-relation pilot. Paired against BC, the best ACT-style configuration is **−13.0 pp [−16.4, −9.6]**.

## What this is not

No real robot and no sim-to-real claim. State observations only — no pixels, so no image-based ACT or Diffusion Policy. No VLA and no language model trained from scratch: the language side is a bag-of-words compositional parser over eight spatial relations, not an open-vocabulary system. One held-out relation rather than a broad language benchmark. Deployment numbers are laptop inference, not edge hardware. The ROS2 result is a WSL2 simulation closed loop, not a production robot stack.

**Roadmap.** The 3-seed post-training grid, ACT-style action-chunking ablation and ROS2 + ONNX minimal closed loop are complete. The current honest conclusion is that DAgger→RFT is the replicated positive result, ACT-style is implemented and measured but does not beat BC in this state-only small-data setting, and ROS2 proves simulation integration rather than algorithmic novelty. Next: learned goal regression to replace the relation→goal lookup, GitHub mirror and final interview packaging. Pixel-based policies and cloud VLA work stay outside the local core.

## Goal-mask invariant

Gymnasium-Robotics Fetch observations are dictionaries containing `observation`, `achieved_goal`, and `desired_goal`. `FetchGoalMaskWrapper` exposes only the flat `observation` vector to the policy and stores the goal for the evaluator. This is required for the language-grounding experiment: the policy must infer the target from the instruction, not read the goal coordinates.

Fetch **v4** is the MuJoCo backend used here (`FetchReach-v4`, etc.); the legacy v1 environments require `mujoco_py` and are intentionally not used. Importing `gymnasium_robotics` may print an Adroit-v1 warning; it is unrelated to Fetch v4.

## Quickstart

```bash
git clone https://gitee.com/KevinZhou333/langact.git
cd langact
python -m venv .venv
.venv/Scripts/python.exe -m pip install -U pip

# This project runs on CPU only, so install torch from the CPU wheel index
# (torch==2.14.1+cpu is what the pinned version resolves to there).
.venv/Scripts/python.exe -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r requirements.txt

.venv/Scripts/python.exe -m pip install -e .   # needed for `python -m langact.data.collect_demos`
.venv/Scripts/python.exe scripts/smoke_test.py # MuJoCo + Fetch v4 + goal mask sanity
.venv/Scripts/python.exe -m pytest             # 14 tests, including the invariant guards
```

Python 3.12 and the exact versions used for the published results are recorded in
`results/manifest.json` (`environment` block); MuJoCo rendering is not required —
everything runs headless, and `scripts/render_demo.py` is the only thing that needs
offscreen rendering.

Two commands re-derive the claims rather than trusting them:

```bash
.venv/Scripts/python.exe scripts/build_manifest.py   # recomputes every published number + CI
.venv/Scripts/python.exe scripts/dump_configs.py --check  # configs must match the checkpoints
```

## Repository layout

```text
configs/                 generated records of what produced each checkpoint (not inputs)
src/langact/envs/        Fetch env wrappers, language templates, perturbations
src/langact/data/        demonstration collection and datasets
src/langact/policies/    language-conditioned policies
src/langact/posttrain/   DAgger and RFT
src/langact/eval/        rollout, instruction splits, metrics
src/langact/deploy/      ONNX export and ONNX Runtime inference wrapper
scripts/                 smoke test and training entry points
ros2_ws/                 WSL2 ROS2 minimal closed-loop package
tests/                   unit tests
```

Each run persists its resolved settings inside the checkpoint (`config`, `run_config`, `posttrain`) and `evaluate_fresh.py` writes its full invocation into every result file under `protocol`. `scripts/dump_configs.py` turns those records into `configs/*.yaml`, and `results/manifest.json` indexes every published number with its bootstrap and paired intervals — `dump_configs.py --check` fails if the config files drift from the checkpoints. Older checkpoints that predate `run_config` say so explicitly and carry the documented command instead of invented values.

## Status (updated 2026-11-04)

The first end-to-end local pipeline is working across all three Fetch v4 tasks, and the PickAndPlace post-training grid is now complete across 3 training seeds.

- Reach/PickAndPlace: 200 scripted demonstrations per task (25 per relation); Push: 400 (50 per relation after refinement).
- Discrete global goal grid; the policy is trained with a language-derived goal vector and the previous action.
- BC policies: Gaussian head, goal mask; Reach/PickAndPlace 100 epochs, Push 200 epochs with hidden 512 (these come from the reproduce commands below — the seed-0 checkpoints did not persist `run_config`, and `configs/*.yaml` says so rather than inventing values).
- Shared compositional parser: instruction → depth (front/center/back) + horizontal (left/center/right) → relation → task-specific goal. It is trained across all three tasks.
- Held-out relation: `back-right` (both component words are seen, the combination is not).
- Every number below is recomputable from the committed JSON in [results/](results), indexed by [results/manifest.json](results/manifest.json) (`scripts/build_manifest.py` regenerates it, including the bootstrap intervals).

Fresh-seed evaluation (new seeds, trivial starts skipped). These are the original seed-0 three-task baselines; the PickAndPlace post-training section below is the 3-seed grid. Intervals are episode-level bootstrap 95% CI (20,000 resamples, seed 0):

| Task | Episodes | Success | 95% CI | Parser |
|---|---:|---:|---:|---:|
| FetchReach | 240 | **240/240 = 100%** | [1.000, 1.000] | 100% |
| FetchPush (BC) | 240 | **210/240 = 87.5%** | [0.833, 0.917] | 100% |
| FetchPush (BC + DAgger) | 240 | **213/240 = 88.8%** | [0.846, 0.925] | 100% |
| FetchPickAndPlace (seed 0 BC) | 400 | **368/400 = 92.0%** | [0.893, 0.945] | 100% |

Held-out `back-right` only (30 episodes for Push, 50 for PickAndPlace):

| Config | Episodes | Success | 95% CI |
|---|---:|---:|---:|
| Push BC | 30 | 18/30 = 60.0% | [0.433, 0.767] |
| Push BC + DAgger | 30 | 23/30 = 76.7% | [0.600, 0.900] |
| PickAndPlace BC (seed 0) | 50 | 49/50 = 98.0% | [0.940, 1.000] |
| PickAndPlace, language goal zeroed | 50 | 7/50 = 14.0% | [0.060, 0.240] |

**The Push DAgger row is not an improvement claim**; the paired test that establishes this is in the post-training section below.

The no-goal ablation is the key control and it *is* decisive: removing the language-derived goal collapses PickAndPlace success from 98% to 14% (disjoint intervals), while the instruction is still parsed correctly on all 50 episodes. The policy is using the instruction-derived goal rather than memorizing a trajectory.

### Post-training and robustness (3 seeds)

Same protocol and same evaluation seeds per cell, so differences are reported as **paired** comparisons. Each PickAndPlace cell is 800 episodes (100 per relation); `results/manifest.json` stores every delta, bootstrap interval and discordant-pair count. The generated table is also stored in [report/grid_table.md](report/grid_table.md).

#### Nominal dynamics

| Configuration | seed 0 | seed 1 | seed 2 | mean | paired Δ vs BC | held-out `back-right` |
|---|---:|---:|---:|---:|---:|---:|
| BC | 741/800 = 92.6% | 695/800 = 86.9% | 758/800 = 94.8% | 91.4% over 3 seeds | base / base / base pp | s0: 99/100, s1: 95/100, s2: 96/100 |
| + DAgger | 741/800 = 92.6% | 657/800 = 82.1% | 792/800 = 99.0% | 91.3% over 3 seeds | +0.0 / -4.8 / +4.2 pp | s0: 97/100, s1: 81/100, s2: 95/100 |
| + RFT | 736/800 = 92.0% | 757/800 = 94.6% | 772/800 = 96.5% | 94.4% over 3 seeds | -0.6 / +7.8 / +1.8 pp | s0: 93/100, s1: 100/100, s2: 97/100 |
| + DAgger then RFT | 777/800 = 97.1% | 772/800 = 96.5% | 791/800 = 98.9% | 97.5% over 3 seeds | +4.5 / +9.6 / +4.1 pp | s0: 99/100, s1: 99/100, s2: 98/100 |
| + RFT x4 (control) | 751/800 = 93.9% | 774/800 = 96.8% | 781/800 = 97.6% | 96.1% over 3 seeds | +1.2 / +9.9 / +2.9 pp | s0: 94/100, s1: 98/100, s2: 97/100 |

#### Moderate dynamics

| Configuration | seed 0 | seed 1 | seed 2 | mean | paired Δ vs BC | held-out `back-right` |
|---|---:|---:|---:|---:|---:|---:|
| BC | 410/800 = 51.2% | 394/800 = 49.2% | 220/800 = 27.5% | 42.7% over 3 seeds | base / base / base pp | s0: 56/100, s1: 50/100, s2: 26/100 |
| + DAgger | 403/800 = 50.4% | 364/800 = 45.5% | 202/800 = 25.2% | 40.4% over 3 seeds | -0.9 / -3.8 / -2.2 pp | s0: 50/100, s1: 32/100, s2: 22/100 |
| + RFT | 498/800 = 62.3% | 452/800 = 56.5% | 194/800 = 24.2% | 47.7% over 3 seeds | +11.0 / +7.2 / -3.2 pp | s0: 61/100, s1: 49/100, s2: 17/100 |
| + DAgger then RFT | 638/800 = 79.8% | 699/800 = 87.4% | 286/800 = 35.8% | 67.6% over 3 seeds | +28.5 / +38.1 / +8.2 pp | s0: 83/100, s1: 80/100, s2: 31/100 |
| + RFT x4 (control) | 548/800 = 68.5% | 546/800 = 68.2% | 247/800 = 30.9% | 55.9% over 3 seeds | +17.2 / +19.0 / +3.4 pp | s0: 66/100, s1: 64/100, s2: 22/100 |

Findings:

- **DAgger alone is not reliable.** Across seeds 0/1/2, the nominal paired deltas vs BC are +0.0, −4.8 and +4.2 pp; under moderate perturbation the deltas are −0.9, −3.8 and −2.2 pp. The retuned recipe avoids the earlier catastrophic 50-epoch/lr 1e-4 failure, but DAgger by itself is not the main positive result.
- **DAgger→RFT is the replicated positive result.** The nominal paired deltas vs BC are +4.5 pp [+2.4, +6.6], +9.6 pp [+7.1, +12.2] and +4.1 pp [+2.5, +5.9]. Under moderate perturbation the deltas are +28.5 pp [+24.2, +32.9], +38.1 pp [+34.2, +42.0] and +8.2 pp [+4.4, +12.1]. All six intervals exclude zero.
- **RFT alone does not replicate the old robustness claim.** The earlier seed-0 result was +10.0 pp under moderate perturbation; the 3-seed grid gives +11.0, +7.2 and −3.2 pp. The old claim is therefore retired: RFT can help on some seeds, but it is not a stable robustness mechanism in this task.
- **The ordering still matters.** DAgger→RFT beats the round-matched RFT×4 control by +3.2 / −0.2 / +1.2 pp nominally and +11.2 / +19.1 / +4.9 pp under moderate perturbation. The effect is not just “more fine-tuning”; it is mostly a robustness effect from doing DAgger before RFT.
- **The old accuracy–robustness trade-off is retired.** In the 3-seed grid, DAgger→RFT is highest or statistically near-highest on both nominal and moderate dynamics. Seed 2 is still much harder under perturbation for every policy, but the direction no longer supports “nominal accuracy must cost robustness.”
- **Push remains a negative control.** BC + DAgger vs BC is +1.3 pp [−3.3, +5.8] over 240 shared episodes (17 vs 14 discordant), i.e. no detectable effect.
- **Reactive expert reference.** The closed-loop scripted expert still scores 400/400 nominal and 375/400 moderate in the seed-0 diagnostic, so the earlier DAgger failure was a fine-tuning protocol issue, not a bad teacher.
- **Perturbation decomposition pilot.** A 13-episode-per-cell pilot suggested actuation delay dominates. The full grid did not re-run the single-factor decomposition, so this remains a diagnostic clue rather than a headline result.

Demo: [report/demo.gif](report/demo.gif) shows `left`, `front`, and held-out `back-right` instructions in the same PickAndPlace scene.

Interactive demo: `.venv/Scripts/python.exe scripts/demo_interactive.py --task pick_place --render-window` lets you type English instructions and watch the parsed relation, inferred goal vector, and closed-loop MuJoCo rollout in a live window. Add `--save-gif demo.gif` to record a GIF, or `--no-goal` to reproduce the zero-goal ablation interactively. A recorded held-out example is [report/demo_interactive.gif](report/demo_interactive.gif).

Project preview: [report/demo_video.mp4](report/demo_video.mp4) is a short MP4 summary of the pipeline, held-out result, post-training evidence and deployment boundaries. A GIF fallback is [report/demo_slideshow.gif](report/demo_slideshow.gif). Regenerate them with `.venv/Scripts/python.exe scripts/make_demo_slideshow.py --out report/demo_video.mp4 --fps 10 --slide-seconds 15 --max-demo-frames 240`.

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

### INT8 quantization

Dynamic INT8 quantization reduces model size by ~3.5×, but the latency and success effects are task-dependent:

| Task | FP32 size | INT8 size | FP32 success | INT8 success | INT8 95% CI | INT8 p50 |
|---|---:|---:|---:|---:|---:|---:|
| Reach | 0.343 MB | 0.099 MB | 100.0% | 95.0% (`left` 18/30 = 60%) | [0.921, 0.975] | 0.0241 ms |
| Push (DAgger) | 1.209 MB | 0.319 MB | 88.8% | 90.0% | [0.863, 0.938] | 0.0303 ms |
| PickAndPlace | 0.358 MB | 0.103 MB | 92.0% | 91.0% | [0.880, 0.938] | 0.0289 ms |

INT8 is not a free win for tiny MLPs: it is a size win, a mixed latency result, and a **real** accuracy loss on one direction of Reach — the INT8 Reach interval [0.921, 0.975] excludes the FP32 240/240 result, so that regression is not sampling noise. The Push and PickAndPlace FP32→INT8 differences stay inside overlapping intervals and are reported as no detectable change. Reproduce:

```bash
.venv/Scripts/python.exe scripts/quantize_onnx.py --runs 500
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --onnx-model checkpoints/onnx/pick_place_policy_int8.onnx --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results/int8_pick_place
```

INT8 success results: [results/int8_pick_place](results/int8_pick_place/pick_place_fresh_eval.json), [results/int8_push](results/int8_push/push_fresh_eval.json), [results/int8_reach](results/int8_reach/reach_fresh_eval.json); latency data: [results/deploy/quant_benchmark.json](results/deploy/quant_benchmark.json).

### OpenVINO CPU / iGPU / NPU

OpenVINO sees all three devices on this laptop (`CPU`, `Intel Graphics`, `Intel AI Boost`). For these tiny MLPs, extra accelerators do not help because dispatch overhead dominates:

| Device | Reach p50 | Push p50 | PickPlace p50 |
|---|---:|---:|---:|
| ONNX Runtime CPU (FP32) | **0.0217 ms** | **0.0340 ms** | **0.0220 ms** |
| OpenVINO CPU | 0.0524 ms | 0.0876 ms | 0.0539 ms |
| OpenVINO iGPU | 0.2475 ms | 0.2619 ms | 0.2626 ms |
| OpenVINO NPU | 0.2505 ms | 0.2803 ms | 0.2998 ms |

OpenVINO IR is smaller (0.211/0.644/0.218 MB vs ONNX 0.343/1.209/0.358 MB) and output difference is below `2e-4`, but latency is worse for this model scale. Reproduce:

```bash
.venv/Scripts/python.exe scripts/benchmark_openvino.py --runs 500
```

Results: [results/deploy/openvino_benchmark.json](results/deploy/openvino_benchmark.json). This is the main deployment lesson: **measure before assuming NPU/iGPU is faster; for tiny policies, ONNX Runtime CPU is the best choice.**

### ROS2 + ONNX closed loop

The minimal ROS2 integration runs inside WSL2 Ubuntu-24.04 with ROS2 Jazzy. It is intentionally small:

```text
MuJoCo env node
  -> publishes /langact/request {instruction, observation}
policy node
  -> loads relation_parser.onnx + pick_place_policy.onnx
  -> publishes /langact/action
env node
  -> applies action and records success/latency
```

Measured on FetchPickAndPlace `back-right`, 50 fresh episodes:

| Metric | Result |
|---|---:|
| ROS2 closed-loop success | **47/50 = 94.0%** |
| mean steps | 32.5 |
| observation→action latency p50 | **10.74 ms** |
| observation→action latency p95 | 10.95 ms |

This is **simulation integration**, not real-robot deployment. The latency includes ROS2 transport and JSON message overhead; direct ONNX inference remains sub-0.05 ms. Reproduce from WSL:

```bash
bash ros2_ws/setup_wsl.sh
cd ~/langact_ros_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch langact_onnx_policy langact_ros_closed_loop.launch.py
```

Results: [results/ros2/closed_loop_result.json](results/ros2/closed_loop_result.json).

Reproduce:

```bash
.venv/Scripts/python.exe -m langact.data.collect_demos --episodes-per-relation 25 --max-steps 120 --overwrite
.venv/Scripts/python.exe scripts/train_language_policy.py --task reach --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe -m langact.data.collect_demos --tasks push --episodes-per-relation 50 --max-steps 120 --overwrite
.venv/Scripts/python.exe scripts/train_language_policy.py --task push --epochs 200 --chunk-size 1 --hidden-dim 512 --eval-test
.venv/Scripts/python.exe scripts/train_language_policy.py --task pick_place --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe scripts/train_shared_relation_parser.py --epochs 300 --hidden-dim 128
.venv/Scripts/python.exe scripts/train_act.py --task pick_place --epochs 100 --chunk-size 1 --history-length 4 --d-model 128 --nhead 4 --num-encoder-layers 2 --num-decoder-layers 2 --dim-feedforward 256 --lr 0.0003 --loss nll --out checkpoints/experimental/act_chunk1_hist4_nll --seed 0
cp checkpoints/experimental/act_chunk1_hist4_nll/pick_place_act.pt checkpoints/pick_place_act_chunk1_hist4.pt
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_act_chunk1_hist4.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 100 --out results/act_chunk1_hist4_nll
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/reach
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/push_bc
.venv/Scripts/python.exe scripts/train_dagger.py --task push --expert reactive --checkpoint checkpoints/push_bc.pt --epochs 50 --rollouts-per-relation 5 --max-steps 120 --eval-test
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/push_dagger
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results/pick_place
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --relations back-right --episodes-per-relation 50 --no-goal --out results/pick_place_no_goal
.venv/Scripts/python.exe scripts/render_demo.py --relations left front back-right --out report/demo.gif
.venv/Scripts/python.exe scripts/build_manifest.py
.venv/Scripts/python.exe scripts/render_grid_table.py --out report/grid_table.md
.venv/Scripts/python.exe scripts/dump_configs.py
```

The trained policies (`checkpoints/*.pt`, `checkpoints/onnx/*.onnx`), the parser checkpoint and every evidence JSON are committed, so evaluation and benchmarking run without retraining; retraining commands above regenerate them.

## Next

The 3-seed post-training grid is complete. The v1.1 conclusion is now:

- DAgger alone is mixed and not a reliable method on this task.
- DAgger→RFT is the replicated positive result across seeds 0/1/2, both nominal and moderate.
- RFT-alone robustness is seed-dependent and the old single-seed claim is retired.

What remains:

1. **Learned goal grounding** — replace the relation→goal lookup with instruction→3D-goal regression and add genuinely unseen paraphrases.
2. **Robustness diagnostics** — re-run the perturbation decomposition at full sample size and treat actuation delay as its own axis if it remains dominant.
3. **Final interview packaging** — GitHub mirror, MP4 refresh, resume bullets and interview Q&A.

ONNX FP32/INT8 and OpenVINO CPU/iGPU/NPU benchmarks are done. For tiny MLPs, ONNX Runtime CPU wins; INT8 is a size win but not uniformly faster, and on Reach it measurably costs 5 points (paired −5.0 pp [−7.9, −2.5]).

## License

MIT. See [LICENSE](LICENSE).
