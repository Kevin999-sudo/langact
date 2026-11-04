# LangAct Local

State-only language-conditioned manipulation on MuJoCo Fetch, trained and measured entirely on a laptop CPU, with every published number recomputable from the committed result files.

## What the evidence says

Three tasks (`FetchReach`, `FetchPush`, `FetchPickAndPlace`), eight discrete spatial relations, 200-400 scripted demonstrations per task, 90k-320k-parameter Gaussian policies, CPU-only training. Method comparisons are **paired** — same evaluation seeds, bootstrap 95% intervals over shared episodes — because comparing marginal intervals would hide effects this study can actually resolve. `report/REPORT.md` carries the full treatment.

- **The instruction is the only source of the goal, and the policy really uses it.** `desired_goal`/`achieved_goal` are masked out of the observation and the goal reaches the policy only through a compositional parser. Zeroing that language-derived goal on the *held-out* relation collapses PickAndPlace from 98.0% (49/50) to 14.0% (7/50) while the parser stays correct on all 50 episodes — disjoint intervals.
- **Unseen spatial composition works.** `back-right` is never trained as a pair although both of its component words appear in training: 98.0% success on PickAndPlace and 100% parser accuracy across the 75 held-out episodes over the three tasks.
- **Post-training is not a free win, and the negative results stay in the repo.** RFT does not move nominal accuracy (−1.0 pp, interval covers zero) yet adds **+10.0 pp [+4.0, +16.3] under perturbation**. DAgger has **no detectable effect on Push** (+1.3 pp [−3.3, +5.8]) and, before its fine-tuning strength was retuned using training-relation validation only, cost PickAndPlace 49 points; the complete recipe sweep that established this is published rather than summarised.
- **Deployment figures are measurements, not adjectives.** ONNX Runtime CPU p50 is 0.022-0.034 ms; dynamic INT8 is ~3.5× smaller but measurably worse on one Reach direction (−5.0 pp [−7.9, −2.5]); OpenVINO on iGPU and NPU is **slower** than CPU at this model size.

## What this is not

No real robot and no sim-to-real claim. State observations only — no pixels, so no image-based ACT or Diffusion Policy. No VLA and no language model trained from scratch: the language side is a bag-of-words compositional parser over eight spatial relations, not an open-vocabulary system. One held-out relation rather than a broad language benchmark. Deployment numbers are laptop inference, not edge hardware, and there is no ROS2 integration yet.

**Roadmap.** A 3-seed replication of the post-training grid is running now and will either promote or retire the single-seed claims above. After that: ACT-style action chunking, learned goal regression to replace the relation→goal lookup, a diffusion-style policy, a Chinese-instruction ablation, and a ROS2 + ONNX closed loop in WSL2. Pixel-based policies and cloud VLA work stay outside the local core.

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
tests/                   unit tests
```

Each run persists its resolved settings inside the checkpoint (`config`, `run_config`, `posttrain`) and `evaluate_fresh.py` writes its full invocation into every result file under `protocol`. `scripts/dump_configs.py` turns those records into `configs/*.yaml`, and `results/manifest.json` indexes every published number with its bootstrap and paired intervals — `dump_configs.py --check` fails if the config files drift from the checkpoints. Older checkpoints that predate `run_config` say so explicitly and carry the documented command instead of invented values.

## Status (updated 2026-11-03)

The first end-to-end local pipeline is working across all three Fetch v4 tasks:

- Reach/PickAndPlace: 200 scripted demonstrations per task (25 per relation); Push: 400 (50 per relation after refinement).
- Discrete global goal grid; the policy is trained with a language-derived goal vector and the previous action.
- BC policies: Gaussian head, goal mask; Reach/PickAndPlace 100 epochs, Push 200 epochs with hidden 512 (these come from the reproduce commands below — the seed-0 checkpoints did not persist `run_config`, and `configs/*.yaml` says so rather than inventing values).
- Shared compositional parser: instruction → depth (front/center/back) + horizontal (left/center/right) → relation → task-specific goal. It is trained across all three tasks.
- Held-out relation: `back-right` (both component words are seen, the combination is not).
- Every number below is recomputable from the committed JSON in [results/](results), indexed by [results/manifest.json](results/manifest.json) (`scripts/build_manifest.py` regenerates it, including the bootstrap intervals).

Fresh-seed evaluation (new seeds, trivial starts skipped). Intervals are episode-level bootstrap 95% CI (20,000 resamples, seed 0):

| Task | Episodes | Success | 95% CI | Parser |
|---|---:|---:|---:|---:|
| FetchReach | 240 | **240/240 = 100%** | [1.000, 1.000] | 100% |
| FetchPush (BC) | 240 | **210/240 = 87.5%** | [0.833, 0.917] | 100% |
| FetchPush (BC + DAgger) | 240 | **213/240 = 88.8%** | [0.846, 0.925] | 100% |
| FetchPickAndPlace | 400 | **368/400 = 92.0%** | [0.893, 0.945] | 100% |

Held-out `back-right` only (30 episodes for Push, 50 for PickAndPlace):

| Config | Episodes | Success | 95% CI |
|---|---:|---:|---:|
| Push BC | 30 | 18/30 = 60.0% | [0.433, 0.767] |
| Push BC + DAgger | 30 | 23/30 = 76.7% | [0.600, 0.900] |
| PickAndPlace BC | 50 | 49/50 = 98.0% | [0.940, 1.000] |
| PickAndPlace, language goal zeroed | 50 | 7/50 = 14.0% | [0.060, 0.240] |

**The Push DAgger row is not an improvement claim**; the paired test that establishes this is in the post-training section below.

The no-goal ablation is the key control and it *is* decisive: removing the language-derived goal collapses PickAndPlace success from 98% to 14% (disjoint intervals), while the instruction is still parsed correctly on all 50 episodes. The policy is using the instruction-derived goal rather than memorizing a trajectory.

### Post-training and robustness (seed 0, in progress)

Same protocol and same evaluation seeds per cell, so differences are reported as **paired** comparisons (each policy is scored on identical initial states, which is more powerful than comparing marginal intervals). 400 episodes per cell (50 per relation); `results/manifest.json` stores every delta and interval.

| PickAndPlace policy | Nominal success | Paired Δ vs BC | Moderate success | Paired Δ vs BC (moderate) |
|---|---:|---:|---:|---:|
| BC | 92.0% | — | 54.0% | — |
| BC + RFT | 91.0% | −1.0 pp [−5.0, +3.0] | **64.0%** | **+10.0 pp [+4.0, +16.3]** |
| BC + DAgger | 43.0% | **−49.0 pp [−54.3, −43.5]** | 12.8% | **−41.3 pp [−47.0, −35.5]** |
| BC + DAgger + RFT | **98.5%** | **+6.5 pp [+3.8, +9.5]** | 24.0% | **−30.0 pp [−36.0, −23.8]** |
| Scripted reactive expert | 100.0% (400/400) | — | 93.8% (375/400) | +39.8 pp [+34.3, +45.3] |

Two results, both negative for the naive story and both honest:

- **RFT does nothing on nominal dynamics and clearly helps under perturbation.** Rejection sampling only reinforces what the policy already does, so it cannot raise a 92% ceiling; but it trains on *noisy* self-generated successes, and that buys +10 points of robustness with the interval excluding zero. RFT is reported here as a robustness mechanism, not an accuracy mechanism.
- **DAgger destroyed the PickAndPlace policy, and the cause was our fine-tuning recipe rather than the teacher.** The damaging configuration (50 epochs, lr 1e-4) costs 49 points (BC wins 207 episodes, DAgger 11) and takes the held-out `back-right` from 98% to 0%. The reactive expert that supplies the labels scores 400/400 on the same protocol, so label quality is not the bottleneck. Sweeping the fine-tuning strength on **the seven training relations only** (validation seeds 700,000+, where BC scores 90.0%) gives: 5×3e-5 → 92.1%, 10×3e-5 → 92.1%, 5×1e-4 → 80.0%, 10×1e-4 → 59.3%, 20×3e-5 → 65.7%, 20×1e-4 → 47.9%, 50×3e-5 → 55.0%, 50×1e-4 → 45.0%. Damage is monotone in optimizer exposure with a cliff between 10 and 20 epochs, so the grid carries 5 epochs × 3e-5. The honest half of that sentence: **no configuration beats BC by more than noise** (92.1% vs 90.0% on 140 episodes), so the claim is "we could not find a DAgger recipe that helps this task", not "DAgger works once tuned". A separate diagnostic on the evaluation protocol (5 epochs at lr 1e-4, i.e. 79.0% nominal) is what first revealed the dose dependence; it was a post-hoc diagnosis, not the selection criterion. Full sweep: `results/tuning/`, indexed in the manifest.

For Push, the paired test replaces the earlier directional claim: BC + DAgger vs BC is **+1.3 pp [−3.3, +5.8]** over 240 shared episodes (17 vs 14 discordant), i.e. **no detectable effect**, not an improvement.

The four PickAndPlace rows also show an **accuracy–robustness trade-off**: nominal accuracy is highest exactly where perturbation success is lowest (DAgger+RFT: 98.5% nominal but 24.0% moderate; RFT alone: 91.0% nominal, 64.0% moderate). The dose explanation is ruled out by a round-matched control: **BC + RFT for 4 rounds without DAgger reaches only 92.75% (paired +0.75 pp [−2.5, +4.0], indistinguishable from BC)**, so the +6.5 pp belongs to the DAgger→RFT ordering rather than to extra fine-tuning. The reading is that DAgger sharpens the policy onto the expert's precise nominal trajectory and RFT then re-anchors it on its own successes — accurate on nominal dynamics, brittle off them. Robustness ranking is training-length-independent anyway: RFT-alone and DAgger+RFT got the same number of RFT rounds and differ by 40 points under perturbation. All of this is **seed 0**; the 3-seed grid is what turns it from an interesting single run into a claim.

The robustness gap also has a reference point: the closed-loop reactive expert keeps 93.8% of its nominal success under the same perturbation, while the learned BC policy loses 38 points (paired −38.4 pp [−44.2, −32.7]). The fragility belongs to the learned open-loop-ish policy, not to the task, which is what a properly tuned closed-loop post-training recipe should target.

Perturbation decomposition on BC (13 episodes per cell, pilot): position noise 92%, mass ×1.5 100%, friction 92%, action noise 85%, **one control step of delay 38%**, all combined 62%. Actuation delay dominates; the full grid will re-measure this at 100 episodes per relation.

Demo: [report/demo.gif](report/demo.gif) shows `left`, `front`, and held-out `back-right` instructions in the same PickAndPlace scene.

Interactive demo: `.venv/Scripts/python.exe scripts/demo_interactive.py --task pick_place --render-window` lets you type English instructions and watch the parsed relation, inferred goal vector, and closed-loop MuJoCo rollout in a live window. Add `--save-gif demo.gif` to record a GIF, or `--no-goal` to reproduce the zero-goal ablation interactively. A recorded held-out example is [report/demo_interactive.gif](report/demo_interactive.gif).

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

Reproduce:

```bash
.venv/Scripts/python.exe -m langact.data.collect_demos --episodes-per-relation 25 --max-steps 120 --overwrite
.venv/Scripts/python.exe scripts/train_language_policy.py --task reach --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe -m langact.data.collect_demos --tasks push --episodes-per-relation 50 --max-steps 120 --overwrite
.venv/Scripts/python.exe scripts/train_language_policy.py --task push --epochs 200 --chunk-size 1 --hidden-dim 512 --eval-test
.venv/Scripts/python.exe scripts/train_language_policy.py --task pick_place --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe scripts/train_shared_relation_parser.py --epochs 300 --hidden-dim 128
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/reach
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/push_bc
.venv/Scripts/python.exe scripts/train_dagger.py --task push --expert reactive --checkpoint checkpoints/push_bc.pt --epochs 50 --rollouts-per-relation 5 --max-steps 120 --eval-test
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/push_dagger
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results/pick_place
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --relations back-right --episodes-per-relation 50 --no-goal --out results/pick_place_no_goal
.venv/Scripts/python.exe scripts/render_demo.py --relations left front back-right --out report/demo.gif
.venv/Scripts/python.exe scripts/build_manifest.py
.venv/Scripts/python.exe scripts/dump_configs.py
```

The trained policies (`checkpoints/*.pt`, `checkpoints/onnx/*.onnx`), the parser checkpoint and every evidence JSON are committed, so evaluation and benchmarking run without retraining; retraining commands above regenerate them.

## Next

The DAgger protocol step is done: epochs/lr were swept on training-relation validation only, no recipe beat BC by more than noise, and the grid carries 5 epochs × 3e-5. What remains:

1. **Main grid (running now)** — BC / DAgger / RFT / DAgger→RFT / RFT×4 control × 3 training seeds × nominal/moderate, 100 episodes per relation, paired intervals per cell. This is what either promotes the single-seed claims above or retires them.
2. **Robustness** — re-run the perturbation decomposition at full sample size, treat actuation delay as its own axis since it dominates, and add one domain-randomised training row rather than a full cross.
3. **ACT-style action chunking** — Transformer encoder-decoder, chunk prediction with temporal ensemble, chunk-length ablation against the same BC baseline, and ONNX latency for the larger model.
4. **Learned goal grounding** — replace the relation→goal lookup with instruction→3D-goal regression and add genuinely unseen paraphrases.
5. **ROS2 + ONNX closed loop** in WSL2, reported as simulation integration.

ONNX FP32/INT8 and OpenVINO CPU/iGPU/NPU benchmarks are done. For tiny MLPs, ONNX Runtime CPU wins; INT8 is a size win but not uniformly faster, and on Reach it measurably costs 5 points (paired −5.0 pp [−7.9, −2.5]).

## License

MIT. See [LICENSE](LICENSE).
