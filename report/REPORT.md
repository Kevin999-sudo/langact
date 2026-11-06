# LangAct Local: Language-Conditioned Manipulation with a Masked Goal and Compositional Relation Parsing

**Project report — 2026-11-04**

## Abstract

We study whether a lightweight, locally trainable policy can follow spatial language in simulated manipulation without receiving the goal coordinates. The policy sees robot/object state and an instruction such as “put the block on the back-right target”, but never sees `desired_goal`. A shared compositional parser maps the instruction to a depth term and a horizontal term, and a goal-conditioned behavior-cloning policy uses the resulting goal vector plus the previous action to act. On three MuJoCo Fetch tasks, the original seed-0 baselines are 100% (Reach), 88.8% (Push with DAgger), and 92.0% (PickAndPlace). The 3-seed PickAndPlace post-training grid gives BC 91.4% nominal and 42.7% moderate, while DAgger→RFT reaches 97.5% nominal and 67.6% moderate; the DAgger→RFT paired gains vs BC are positive on all seeds and all intervals exclude zero. Zeroing the language-derived goal vector drops PickAndPlace `back-right` from 98% to 14% while the parser still reads the instruction. This is a controlled local-first study, not a claim of a new foundation model.

## 1. Introduction

Language-conditioned manipulation policies typically receive an image (or state), an instruction, and sometimes a goal specification. A central engineering question is: **how much of the task is solved by the instruction, and how much is solved by a goal coordinate handed to the policy?**

If the goal coordinate is always available, a policy can succeed without learning language at all. If the instruction is coarse (for example, only a spatial relation) while the goal is sampled continuously, the task becomes partially observable: the policy cannot infer the precise target from the text. Both failure modes make a “language-conditioned” result hard to interpret.

This project isolates the problem on a small, reproducible benchmark:

- MuJoCo Fetch, state observations, CPU training.
- Three tasks: Reach, Push, PickAndPlace.
- Eight discrete spatial relations and a fixed goal grid per relation.
- The policy observation masks `desired_goal` and `achieved_goal`; the goal enters only through the instruction.
- A compositional parser predicts depth and horizontal components separately.
- The policy receives the parser-derived goal vector and the previous action.

![LangAct architecture](architecture.png)

The resulting system is intentionally modest: small MLPs, scripted demonstrations, no real robot, no VLA. The contribution is the **experimental control**: the goal is removed from the observation, the instruction-to-goal mapping is explicit, and the no-goal ablation tests whether the language-derived goal is doing the work.

## 2. Related Work

- **Behavior cloning / ACT**: action-chunking transformers and low-cost bimanual manipulation established the modern imitation-learning baseline. We use a simpler per-step Gaussian policy; action chunking was tested but was worse in this small-data regime.
- **Diffusion Policy**: models action sequences through iterative denoising. We treat it as a future architecture comparison (Stage 1.5), not as a claim in this report.
- **DAgger**: interactive imitation learning that labels student-visited states with an expert. We use a reactive Push expert for a Push-only DAgger experiment; PickAndPlace remains BC-only in this report.
- **TinyVLA / MiniVLA / SmolVLA**: VLA models and distillation from larger VLA teachers. These motivate a future Stage 2, but this report does not train or distill a VLA.
- **Gymnasium-Robotics Fetch**: the task suite and MuJoCo backend used here.

The project does not claim novelty over these methods. It is a local-first empirical study of goal masking, compositional instructions, and a controlled ablation.

## 3. Method

### 3.1 Task suite and discrete goal grid

We use `FetchReach-v4`, `FetchPush-v4`, and `FetchPickAndPlace-v4`. The environment’s default goal is sampled continuously. We replace it with a fixed grid of eight relations in the robot’s initial frame:

```text
left, right, front, back,
front-left, front-right, back-left, back-right
```

Each relation has one canonical goal position. This makes the instruction sufficient to identify the target. The object start position is still randomized.

### 3.2 Goal masking

`FetchGoalMaskWrapper` exposes only the flat `observation` vector to the policy. `desired_goal` and `achieved_goal` are stored on the wrapper for evaluation and are never part of the policy input. The evaluator still computes success against the intended goal.

### 3.3 Compositional relation parser

A shared parser is trained across the three tasks. It has two heads:

```text
instruction -> bag-of-words encoder -> depth head (front / center / back)
                                     -> horizontal head (left / center / right)
```

The predicted components are composed into a relation and mapped to the canonical goal. Hyphenated compounds are tokenized into component words, so `back-right` is represented by `back` and `right`, both seen during training. The parser is evaluated on the held-out combination `back-right`; it reaches 100% component and composed accuracy on all 75 held-out episodes across the three tasks.

### 3.4 Goal-conditioned BC policy

The policy is a small MLP with FiLM text conditioning:

```text
observation (goal-masked) ─┐
language-derived goal vector ├─> MLP -> Gaussian(mean, std) -> action
previous action ────────────┘
```

Key choices:

- The goal vector is the language-derived canonical goal, normalized by the observation statistics.
- The previous action is included as a cheap memory feature; it helps disambiguate approach, grasp, lift, and place phases.
- The Gaussian head uses a standard-deviation floor (`min_std=0.05`); a deterministic MSE head would collapse the distribution and make rejection-sampling post-training useless.
- Loss: Gaussian negative log-likelihood.
- Training: 100 epochs for Reach/PickAndPlace, 200 epochs for Push; 200 demos for Reach/PickAndPlace, 400 for Push; CPU only.

### 3.5 DAgger

Push is contact-rich and the BC policy loses contact on some held-out directions. We add a state-feedback Push expert that first moves above a point behind the block, descends, then follows the block with a push target slightly ahead of it. DAgger collects 5 student rollouts per training relation (35 total), labels student-visited states with the reactive expert, and fine-tunes on demonstrations plus 821 corrections for 50 epochs. The same routine, with a reactive PickAndPlace expert substituted, is applied to PickAndPlace (35 rollouts, 1,225 corrections); the labelled state records the language-derived goal and the previous action so that correction data and demonstration data share the policy's input convention.

### 3.6 Rejection-sampling fine-tuning

RFT needs no expert: the policy rolls itself out stochastically on fresh seeds, transitions from successful episodes are kept, and the policy is fine-tuned on demonstrations plus its own successes for 2 rounds of 20 epochs, K = 12 samples per training instruction, sampling temperature 1.0.

Two guards make the method non-degenerate. First, rollouts are drawn in pairs that share an environment seed and differ only in action noise, so the distance between the two terminal achieved goals measures sampling diversity directly; a Gaussian head whose standard deviation had collapsed during BC would produce identical pairs and no signal. Measured spread: 19.8 cm, with 0 of 1,050 pairs collapsed. Second, RFT seeds are drawn from a range disjoint from the demonstration seeds and from the evaluation seed range, so no evaluation episode can leak into training data.

### 3.7 Perturbation protocol

Robustness is measured at evaluation time only; all policies are trained on nominal dynamics. Levels (moderate / severe) combine object initial-position noise, object mass scaling, object joint friction, action noise and actuation delay. Perturbations are drawn from an RNG seeded by the episode seed, so a perturbed run is reproducible. Object perturbations are refused on FetchReach, which has no manipulable body, and the wrapper asserts that perturbing the object never moves `desired_goal` — otherwise the instruction would silently refer to a different target. One MuJoCo subtlety is guarded by a test: `mj_setConst`, which is required after a mass change, also resets `qpos` to the model default, so the just-reset state is saved and restored around that call.

### 3.8 Evaluation protocol

- Four disjoint seed ranges keep demonstration, training, tuning and test data separate. Demonstrations use seeds from 0; RFT rollouts draw from 500,000-680,000; hyper-parameter tuning draws from 700,000+ and only ever sees the seven training relations; the reported evaluation protocol uses 100,000+. No policy fine-tuning or recipe choice can therefore touch an evaluation episode.
- Fresh seeds, not demonstration seeds.
- Episodes whose initial achieved goal is already within 0.08 of the intended goal are skipped as trivial.
- 30 episodes per relation for Reach/Push; 50 per relation for the original PickAndPlace baseline; 100 per relation for the 3-seed PickAndPlace post-training grid.
- Success is the environment’s success flag against the intended goal; the policy’s goal vector comes from the instruction parser.
- Aggregate values carry an episode-level bootstrap 95% CI (20,000 percentile resamples, seed 0), recomputed from the episode records by `scripts/build_manifest.py`.
- Method comparisons are **paired** over shared `(relation, seed)` episodes: the reported delta is the mean per-episode success difference, with a bootstrap CI and the discordant-pair counts. Paired intervals are the basis for every effect claim; marginal intervals describe a single configuration.
- All numbers come from the JSON result files indexed in `results/manifest.json`, which also records the environment versions and the command that produced each entry.

## 4. Experiments

### 4.1 Main results

| Task | Demos | Fresh episodes | Success | 95% CI | Held-out `back-right` | Parser |
|---|---:|---:|---:|---:|---:|---:|
| FetchReach | 200 | 240 | **100.0%** | [1.000, 1.000] | 30/30 | 100% |
| FetchPush (BC) | 400 | 240 | **87.5%** | [0.833, 0.917] | 18/30 (60.0%) [0.433, 0.767] | 100% |
| FetchPush (BC + DAgger) | 400 | 240 | **88.8%** | [0.846, 0.925] | 23/30 (76.7%) [0.600, 0.900] | 100% |
| FetchPickAndPlace | 200 | 400 | **92.0%** | [0.893, 0.945] | 49/50 (98.0%) [0.940, 1.000] | 100% |

The shared parser was correct on all 75 held-out episodes. The PickAndPlace held-out result is the strongest evidence that the system can recombine seen component words into an unseen spatial combination.

**The Push DAgger effect is not detectable.** The paired comparison over the 240 shared episodes gives +1.3 pp [−3.3, +5.8] with 17 vs 14 discordant episodes, so the 87.5% → 88.8% aggregate difference is sampling noise, not an improvement. See §4.4 for the paired method and for the PickAndPlace result.

### 4.2 Goal ablation

| Setting | Success | 95% CI |
|---|---:|---:|
| PickAndPlace `back-right`, full language → parser → goal | **49/50 = 98.0%** | [0.940, 1.000] |
| Same policy, language-derived goal vector zeroed | **7/50 = 14.0%** | [0.060, 0.240] |
| Parser accuracy in the no-goal run | **50/50 = 100%** | — |

The parser still reads the instruction in the no-goal run; only the goal vector is removed. The intervals are disjoint, so this is a statistically clean effect: the policy is not merely memorizing a trajectory or exploiting the initial state. The residual 14% is consistent with occasional easy initial configurations; it is not evidence of language grounding.

### 4.3 ONNX deployment benchmark

All three policies were exported to ONNX and benchmarked with ONNX Runtime CPU (batch 1, one intra-op/inter-op thread, 500 runs). These numbers measure policy inference only; the MuJoCo environment and the parser are excluded.

| Task | Params | ONNX size | ORT p50 | ORT p95 |
|---|---:|---:|---:|---:|
| Reach | 89.8k | 0.343 MB | 0.0217 ms | 0.0345 ms |
| Push (DAgger) | 317.9k | 1.209 MB | 0.0340 ms | 0.0415 ms |
| PickAndPlace | 93.8k | 0.358 MB | 0.0220 ms | 0.0347 ms |

The maximum PyTorch-vs-ONNX absolute difference is below `1e-7` for all three policies. This is not an edge-device or ROS2 measurement; it is a reproducible CPU baseline.

Dynamic INT8 quantization reduces model size by about 3.5×, but the effect is task-dependent:

| Task | FP32 size | INT8 size | FP32 success | INT8 success | INT8 p50 |
|---|---:|---:|---:|---:|---:|
| Reach | 0.343 MB | 0.099 MB | 100.0% | 95.0% (`left` 60%) | 0.0241 ms |
| Push (DAgger) | 1.209 MB | 0.319 MB | 88.8% | 90.0% | 0.0303 ms |
| PickAndPlace | 0.358 MB | 0.103 MB | 92.0% | 91.0% | 0.0289 ms |

INT8 is a size win for these tiny MLPs, not a uniform latency or success win. In particular, Reach `left` drops from 100% to 60%, so per-task/per-direction validation is required before deployment.

OpenVINO sees CPU, Intel iGPU, and Intel NPU on the test laptop. For these tiny MLPs, extra accelerators do not help; dispatch overhead dominates:

| Device | Reach p50 | Push p50 | PickPlace p50 |
|---|---:|---:|---:|
| ONNX Runtime CPU (FP32) | 0.0217 ms | 0.0340 ms | 0.0220 ms |
| OpenVINO CPU | 0.0524 ms | 0.0876 ms | 0.0539 ms |
| OpenVINO iGPU | 0.2475 ms | 0.2619 ms | 0.2626 ms |
| OpenVINO NPU | 0.2505 ms | 0.2803 ms | 0.2998 ms |

OpenVINO IR is smaller (0.211/0.644/0.218 MB), and output difference vs ONNX Runtime is below `2e-4`, but ONNX Runtime CPU is the best deployment choice at this model scale. The practical lesson: measure before assuming an NPU/iGPU is faster.

### 4.4 Post-training and robustness on PickAndPlace (3 seeds)

The main grid evaluates BC, DAgger, RFT, DAgger→RFT and an RFT×4 round-matched control for training seeds 0, 1 and 2. Each cell uses 800 fresh-seed episodes (100 per relation). Method comparisons are **paired** over shared `(relation, seed)` episodes; the estimator is the per-episode success difference, with a bootstrap 95% CI over 20,000 resamples and discordant-pair counts. The generated table is also stored in `report/grid_table.md`.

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

**DAgger alone is mixed.** The retuned recipe (5 epochs, lr 3e-5) avoids the earlier catastrophic 50-epoch/lr 1e-4 failure, but DAgger by itself is not the main positive result. Its nominal paired deltas vs BC are +0.0 pp [−2.6, +2.6], −4.8 pp [−8.2, −1.1] and +4.2 pp [+2.6, +6.0]. Under moderate perturbation the deltas are −0.9 pp [−5.4, +3.8], −3.8 pp [−8.2, +0.9] and −2.2 pp [−6.0, +1.5].

**DAgger→RFT is the replicated positive result.** The nominal paired deltas vs BC are +4.5 pp [+2.4, +6.6], +9.6 pp [+7.1, +12.2] and +4.1 pp [+2.5, +5.9]. Under moderate perturbation the deltas are +28.5 pp [+24.2, +32.9], +38.1 pp [+34.2, +42.0] and +8.2 pp [+4.4, +12.1]. All six intervals exclude zero, and held-out `back-right` stays at 98–99% nominally.

**RFT alone is not a stable robustness mechanism.** The earlier seed-0 result was +10.0 pp under moderate perturbation. The 3-seed grid gives +11.0 pp [+6.6, +15.2], +7.2 pp [+3.2, +11.2] and −3.2 pp [−6.6, +0.2]. The old claim is therefore retired: RFT can help on some seeds, but it is not a reliable standalone robustness method here.

**Ordering matters, but the effect is mostly robustness.** DAgger→RFT beats the round-matched RFT×4 control by +3.2 pp [+1.4, +5.2], −0.2 pp [−2.0, +1.5] and +1.2 pp [+0.0, +2.5] nominally, and by +11.2 pp [+7.1, +15.4], +19.1 pp [+15.5, +22.8] and +4.9 pp [+0.8, +8.9] under moderate perturbation. The interpretation is not “extra optimizer exposure”; it is that expert corrections followed by self-generated successes produce a policy that survives off-nominal dynamics better.

**Seed variance under perturbation is real.** Seed 2 is much harder for every policy: BC moderate is 27.5%, compared with 51.2% and 49.2% for seeds 0 and 1. The direction of the method comparison still favors DAgger→RFT, but the absolute moderate numbers should not be read as a single universal ceiling.

**Reactive expert reference.** The closed-loop scripted expert still scores 400/400 nominal and 375/400 moderate in the seed-0 diagnostic. The earlier DAgger failure was therefore a fine-tuning protocol issue, not a bad teacher.

**Perturbation decomposition pilot.** A 13-episode-per-cell pilot suggested actuation delay dominates: position noise 92.3%, mass ×1.5 100%, friction 92.3%, action noise σ=0.05 84.6%, one control step of delay 38.5%, all combined 61.5%. The full grid did not re-run the single-factor decomposition, so this remains a diagnostic clue rather than a headline result.

### 4.5 Failure analysis

- **Push is contact-rich.** BC reaches 87.5% overall but only 60% on held-out `back-right`. DAgger with a reactive Push expert moves the held-out relation to 76.7% and the aggregate to 88.8%; at 30 held-out episodes these intervals overlap, so the gain is directional rather than established (see §4.1). The remaining failures are contact loss and push-height errors.
- **INT8 quantization is a size win, not a uniform speed win.** The 3.5× smaller Reach model loses 5 points of success, concentrated in `left` (18/30), and its bootstrap interval excludes the FP32 result; the same operation is harmless on Push and PickAndPlace. Per-direction validation is required before shipping a quantized policy.
- **PickAndPlace has some weak directions.** `front` and `front-left` are around 80–82%, while `back-right` is 98%. The remaining failures are mostly placement timing and gripper-release errors.
- **Reach is saturated.** State observations plus a goal vector make this task easy; it is a sanity check, not a challenge.
- **The parser is a small compositional classifier.** It is not a language model and does not test open-vocabulary instructions. The held-out relation is one combination, not a broad language benchmark. The mapping from relation to goal is currently a fixed grid lookup, so this stage tests recombination of spatial words rather than continuous language→coordinate grounding.

### 4.6 Recipe selection on validation only

Because the first DAgger configuration was harmful, the fine-tuning strength was retuned before the main grid, using **only the seven training relations** on a third seed range (700,000+, disjoint from demonstrations, RFT sampling and evaluation), 20 episodes per relation (140 total). The BC reference on this protocol scores 90.0%.

| DAgger fine-tune | epochs × lr | Validation success |
|---|---|---:|
| reference | no fine-tuning (BC) | 90.0% |
| | 5 × 1e-4 | 80.0% |
| | **5 × 3e-5** | **92.1%** |
| | 10 × 1e-4 | 59.3% |
| | 10 × 3e-5 | 92.1% |
| | 20 × 1e-4 / 20 × 3e-5 | 47.9% / 65.7% |
| | 50 × 1e-4 / 50 × 3e-5 | 45.0% / 55.0% |

The pattern is monotone in optimizer exposure and the cliff is between 10 and 20 epochs: the earlier −49 pp seed-0 result was a protocol artefact of over-aggressive fine-tuning, not evidence that expert corrections are useless. No configuration beat the BC reference by more than noise on the training-relation validation set (92.1% vs 90.0% on 140 episodes), so the retuned grid carries 5 epochs × 3e-5 — the least-exposed point that still uses the corrections, kept away from the cliff. The full sweep is published under `results/tuning/`.

### 4.7 ACT-style action chunking

We implemented an ACT-style branch: Transformer encoder-decoder, future action chunks, observation history, and temporal ensemble inference. The goal was not to claim full ACT reproduction, but to test whether action chunking helps this state-only, small-data Fetch setting.

Seed 0, PickAndPlace, `history_length=4`, Gaussian NLL loss, 10 episodes per relation:

| Chunk length | First-action | Temporal ensemble |
|---:|---:|---:|
| 1 | 78.75% | n/a |
| 2 | 60.0% | 52.5% |
| 4 | 22.5% | 23.75% |
| 8 | 10.0% | 6.25% |
| 16 | 0% | 0% |

The best configuration, `chunk_size=1 + history=4`, was then evaluated at full grid size: 800 fresh-seed episodes, same seeds as the BC seed-0 grid.

| Policy | Success | Paired Δ vs BC | Discordant episodes |
|---|---:|---:|---:|
| BC seed 0 | 741/800 = 92.6% | base | — |
| ACT-style chunk1 + history4 | 637/800 = 79.6% | **−13.0 pp [−16.4, −9.6]** | ACT wins 49, BC wins 153 |

Conclusion: ACT-style is implemented and measured, but it does **not** beat BC in this setting. The interpretable result is the chunk-length curve: long chunks hurt closed-loop execution strongly, while history plus very short chunks recovers most of the performance. This is reported as a negative/ablation result, not as an ACT success claim.

### 4.8 ROS2 + ONNX closed loop

The ROS2 integration is intentionally minimal and runs entirely inside WSL2 Ubuntu-24.04 with ROS2 Jazzy. The env node creates the MuJoCo FetchPickAndPlace environment, publishes a JSON request containing the instruction and goal-masked observation, subscribes to the action topic, applies the action, and records success. The policy node loads `relation_parser.onnx` and `pick_place_policy.onnx`, predicts the relation from the instruction, converts it to the task-specific goal vector, and publishes the next action.

Measured on `back-right`, 50 fresh episodes:

| Metric | Result |
|---|---:|
| ROS2 closed-loop success | 47/50 = 94.0% |
| mean steps | 32.5 |
| observation→action latency p50 | 10.74 ms |
| observation→action latency p95 | 10.95 ms |

Direct ONNX inference is sub-0.05 ms, so the ROS2 path adds roughly two orders of magnitude of transport and message overhead. That is expected for a Python/ROS2 JSON demo loop. The claim is **simulation integration**, not real-robot deployment or production-grade control.

## 5. Limitations

- **Simulation only.** No real robot, no sim-to-real claim.
- **Scripted demonstrations.** The expert is a hand-written controller; there is no human teleoperation or large-scale robot data.
- **Task-specific policies.** The parser is shared, but each task has its own policy. A single multi-task policy is future work.
- **One held-out relation.** `back-right` is a useful composition test, but not a comprehensive language split.
- **Under-powered Push comparison.** DAgger was evaluated on Push with 30 held-out episodes and a single training seed; the BC vs DAgger difference is inside the sampling noise.
- **Multi-seed evidence is PickAndPlace-specific.** The post-training grid now covers seeds 0/1/2 for PickAndPlace, but Reach, Push, INT8 and the no-goal ablation remain smaller single-seed or seed-0 diagnostics.
- **DAgger alone is not a reliable win.** The retuned recipe avoids the earlier catastrophic failure, but DAgger alone is mixed across seeds and negative under moderate perturbation. The replicated positive result is the DAgger→RFT ordering, not DAgger by itself.
- **Robustness is measured, not trained.** All policies see nominal dynamics during training; the perturbation matrix is evaluation-only and the decomposition that identified actuation delay as the dominant stressor used 13 episodes per cell.
- **No VLA.** Stage 2 (image ACT/DP, SmolVLA teacher, distillation) is future work and requires a cloud GPU.
- **No edge deployment.** ONNX Runtime CPU, dynamic INT8, and OpenVINO CPU/iGPU/NPU are measured on a laptop; a dedicated edge board is not.
- **ROS2 is a minimal simulation loop.** The WSL2 ROS2 integration proves topic-based closed-loop execution, not production robot software, real hardware, or low-latency DDS transport.

## 5.1 Interview hooks

This project is designed to support concrete follow-up questions rather than broad keywords:

- **Why mask the goal?** Because otherwise the policy can read coordinates and ignore language. The no-goal ablation gives a direct answer.
- **Why a discrete relation grid?** It makes the composition test interpretable: `back-right` is unseen as a pair while `back` and `right` are seen separately.
- **Why paired intervals instead of marginal CIs?** Same evaluation seeds make method comparisons more powerful and expose effects that marginal intervals hide.
- **Why publish negative results?** DAgger alone, Push DAgger, INT8 Reach and OpenVINO/NPU all give measurable negative or mixed results. They are part of the project, not hidden.
- **Why not call this a VLA?** The language side is a bag-of-words compositional parser over eight spatial relations, with state observations only.
- **What did ACT-style teach?** It gives a concrete architecture comparison: action chunking and temporal ensemble are implemented and measured, but current state-only small-data results do not justify claiming ACT superiority.
- **What does ROS2 prove?** It proves the policy can be wrapped into a topic-based simulation stack: env node, request/action topics, ONNX inference node and launch file. It does not prove real-robot deployment.

## 6. Next Steps

1. Re-run the perturbation decomposition at full sample size and treat actuation delay as a first-class robustness axis.
2. Add more held-out relations and unseen paraphrases; replace the fixed relation→goal lookup with a learned goal regression branch and compare the two.
3. Refresh the MP4 preview to include the ROS2 closed loop and ACT chunk-length ablation.
4. Create a GitHub mirror for recruiter visibility.
5. Only after the local grounding and packaging work is complete, consider image observations and a cloud VLA teacher.

## 7. Reproducibility

All commands were run from the repository root with the virtualenv interpreter. Exact package versions are recorded after the block.

```bash
# Data
.venv/Scripts/python.exe -m langact.data.collect_demos --episodes-per-relation 25 --max-steps 120 --overwrite
.venv/Scripts/python.exe -m langact.data.collect_demos --tasks push --episodes-per-relation 50 --max-steps 120 --overwrite

# Policies
.venv/Scripts/python.exe scripts/train_language_policy.py --task reach --epochs 100 --chunk-size 1 --eval-test
.venv/Scripts/python.exe scripts/train_language_policy.py --task push --epochs 200 --chunk-size 1 --hidden-dim 512 --eval-test
.venv/Scripts/python.exe scripts/train_language_policy.py --task pick_place --epochs 100 --chunk-size 1 --eval-test

# Shared parser
.venv/Scripts/python.exe scripts/train_shared_relation_parser.py --epochs 300 --hidden-dim 128

# Fresh evaluation
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/reach
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/push_bc
.venv/Scripts/python.exe scripts/train_dagger.py --task push --expert reactive --checkpoint checkpoints/push_bc.pt --epochs 50 --rollouts-per-relation 5 --max-steps 120 --eval-test
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results/push_dagger
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results/pick_place
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --relations back-right --episodes-per-relation 50 --no-goal --out results/pick_place_no_goal

# ONNX CPU benchmark
.venv/Scripts/python.exe scripts/export_onnx.py --runs 500

# INT8 quantization and success check
.venv/Scripts/python.exe scripts/quantize_onnx.py --runs 500
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --onnx-model checkpoints/onnx/pick_place_policy_int8.onnx --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results/int8_pick_place

# OpenVINO CPU/iGPU/NPU benchmark
.venv/Scripts/python.exe scripts/benchmark_openvino.py --runs 500

# Rebuild the evidence index and the confidence intervals used in this report
.venv/Scripts/python.exe scripts/build_manifest.py

# Regenerate configs/*.yaml from the checkpoints (records, not inputs)
.venv/Scripts/python.exe scripts/dump_configs.py
```

Environment actually used (recorded in `results/manifest.json`): Python 3.12.10, `numpy==2.5.3`, `torch==2.14.1+cpu`, `gymnasium==1.4.0`, `gymnasium-robotics==1.4.2`, `mujoco==3.16.0`, `onnxruntime==1.31.0`, `openvino==2026.4.1`. Fetch **v4** is used; the legacy v1 environments require `mujoco_py` and are not used.

Demo: [demo.gif](demo.gif). Interactive language-control demo: [demo_interactive.gif](demo_interactive.gif), reproducible with `scripts/demo_interactive.py`. Project preview: [demo_video.mp4](demo_video.mp4) (GIF fallback: [demo_slideshow.gif](demo_slideshow.gif)), reproducible with `scripts/make_demo_slideshow.py`.

## References

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023.
- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Ross et al., *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011.
- TinyVLA: https://arxiv.org/abs/2409.12514
- MiniVLA: https://ai.stanford.edu/blog/minivla
- SmolVLA: https://huggingface.co/blog/smolvla
- Gymnasium-Robotics: https://robotics.farama.org/
