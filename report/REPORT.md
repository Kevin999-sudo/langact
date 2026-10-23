# LangAct Local: Language-Conditioned Manipulation with a Masked Goal and Compositional Relation Parsing

**Project report — 2026-10-22**

## Abstract

We study whether a lightweight, locally trainable policy can follow spatial language in simulated manipulation without receiving the goal coordinates. The policy sees robot/object state and an instruction such as “put the block on the back-right target”, but never sees `desired_goal`. A shared compositional parser maps the instruction to a depth term and a horizontal term, and a goal-conditioned behavior-cloning policy uses the resulting goal vector plus the previous action to act. On three MuJoCo Fetch tasks, fresh-seed success is 100% (Reach), 88.8% (Push with DAgger), and 92.0% (PickAndPlace); on the held-out combination `back-right`, PickAndPlace reaches 98% and Push improves from 60.0% (BC) to 76.7% (BC + DAgger). Zeroing the language-derived goal vector drops PickAndPlace `back-right` from 98% to 14% while the parser still reads the instruction. This is a controlled local-first study, not a claim of a new foundation model.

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

### 3.5 DAgger for Push

Push is contact-rich and the BC policy loses contact on some held-out directions. We add a state-feedback Push expert that first moves above a point behind the block, descends, then follows the block with a push target slightly ahead of it. DAgger collects 5 student rollouts per training relation (35 total), labels student-visited states with the reactive expert, and fine-tunes on demonstrations plus 821 corrections for 50 epochs. PickAndPlace is not included in this DAgger experiment.

### 3.6 Evaluation protocol

- Fresh seeds, not demonstration seeds.
- Episodes whose initial achieved goal is already within 0.08 of the intended goal are skipped as trivial.
- 30 episodes per relation for Reach/Push; 50 per relation for PickAndPlace.
- Success is the environment’s success flag against the intended goal; the policy’s goal vector comes from the instruction parser.
- All numbers come from the JSON result files in `results/`, `results_reach/`, `results_push/`, and `results_no_goal/`.

## 4. Experiments

### 4.1 Main results

| Task | Demos | Fresh episodes | Success | Held-out `back-right` | Parser |
|---|---:|---:|---:|---:|---:|
| FetchReach | 200 | 240 | **100.0%** | 30/30 | 100% |
| FetchPush (BC) | 400 | 240 | **87.5%** | 18/30 (60.0%) | 100% |
| FetchPush (BC + DAgger) | 400 | 240 | **88.8%** | 23/30 (76.7%) | 100% |
| FetchPickAndPlace | 200 | 400 | **92.0%** | 49/50 (98.0%) | 100% |

The shared parser was correct on all 75 held-out episodes. The PickAndPlace held-out result is the strongest evidence that the system can recombine seen component words into an unseen spatial combination.

### 4.2 Goal ablation

| Setting | Success |
|---|---:|
| PickAndPlace `back-right`, full language → parser → goal | **49/50 = 98.0%** |
| Same policy, language-derived goal vector zeroed | **7/50 = 14.0%** |
| Parser accuracy in the no-goal run | **50/50 = 100%** |

The parser still reads the instruction in the no-goal run; only the goal vector is removed. The large drop shows that the policy is not merely memorizing a trajectory or exploiting the initial state. The residual 14% is consistent with occasional easy initial configurations; it is not evidence of language grounding.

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

### 4.4 Failure analysis

- **Push is contact-rich.** BC reaches 87.5% overall but only 60% on held-out `back-right`. DAgger with a reactive Push expert improves the held-out relation to 76.7% and overall to 88.8%. The remaining failures are contact loss and push-height errors.
- **PickAndPlace has some weak directions.** `front` and `front-left` are around 80–82%, while `back-right` is 98%. The remaining failures are mostly placement timing and gripper-release errors.
- **Reach is saturated.** State observations plus a goal vector make this task easy; it is a sanity check, not a challenge.
- **The parser is a small compositional classifier.** It is not a language model and does not test open-vocabulary instructions. The held-out relation is one combination, not a broad language benchmark.

## 5. Limitations

- **Simulation only.** No real robot, no sim-to-real claim.
- **Scripted demonstrations.** The expert is a hand-written controller; there is no human teleoperation or large-scale robot data.
- **Task-specific policies.** The parser is shared, but each task has its own policy. A single multi-task policy is future work.
- **One held-out relation.** `back-right` is a useful composition test, but not a comprehensive language split.
- **DAgger only on Push.** PickAndPlace remains BC-only; DAgger and RFT are not yet part of its numbers.
- **No VLA.** Stage 2 (image ACT/DP, SmolVLA teacher, distillation) is future work and requires a cloud GPU.
- **No edge/ROS2 deployment.** ONNX Runtime CPU, dynamic INT8, and OpenVINO CPU/iGPU/NPU are measured on a laptop; a dedicated edge board and ROS2 are not.

## 6. Next Steps

1. Extend DAgger to PickAndPlace and reduce the remaining Push contact failures.
2. Add more held-out relations and instruction paraphrases to test composition more broadly.
3. Add image observations and compare with ACT/Diffusion Policy.
4. ONNX FP32/INT8 and OpenVINO CPU/iGPU/NPU benchmarks are done; next add ROS2 deployment if targeting robot-software roles.
5. Only then consider a cloud VLA teacher and reliability-gated distillation.

## 7. Reproducibility

Environment: Python 3.12, `gymnasium==1.4.0`, `mujoco==3.16.0`, `gymnasium-robotics==1.4.2`, PyTorch CPU. Fetch **v4** is used; the legacy v1 environments require `mujoco_py` and are not used.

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
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task reach --policy-checkpoint checkpoints/reach_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results_reach
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results_push
.venv/Scripts/python.exe scripts/train_dagger.py --task push --expert push --checkpoint checkpoints/push_bc.pt --epochs 50 --rollouts-per-relation 5 --max-steps 120 --eval-test
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task push --policy-checkpoint checkpoints/push_dagger.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 30 --out results_push_dagger
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --relations back-right --episodes-per-relation 50 --no-goal --out results_no_goal

# ONNX CPU benchmark
.venv/Scripts/python.exe scripts/export_onnx.py --runs 500

# INT8 quantization and success check
.venv/Scripts/python.exe scripts/quantize_onnx.py --runs 500
.venv/Scripts/python.exe scripts/evaluate_fresh.py --task pick_place --policy-checkpoint checkpoints/pick_place_bc.pt --onnx-model checkpoints/onnx/pick_place_policy_int8.onnx --parser-checkpoint checkpoints/shared_relation_parser.pt --episodes-per-relation 50 --out results_onnx_int8

# OpenVINO CPU/iGPU/NPU benchmark
.venv/Scripts/python.exe scripts/benchmark_openvino.py --runs 500
```

Demo: [demo.gif](demo.gif).

## References

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023.
- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Ross et al., *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011.
- TinyVLA: https://arxiv.org/abs/2409.12514
- MiniVLA: https://ai.stanford.edu/blog/minivla
- SmolVLA: https://huggingface.co/blog/smolvla
- Gymnasium-Robotics: https://robotics.farama.org/
