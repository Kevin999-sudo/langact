# LangAct Local — One-Page Summary

**Question:** can a lightweight, locally trained policy follow spatial language without receiving the goal coordinates?

**Setup:** MuJoCo Fetch (state observations), three tasks, eight discrete spatial relations, CPU-only training.

**Key design choices**

- `desired_goal` / `achieved_goal` are masked from the policy; the goal enters only through the instruction, resolved onto a fixed discrete goal grid.
- A shared compositional parser predicts depth (`front/center/back`) and horizontal (`left/center/right`) separately, then composes the relation; the BC policy receives that goal vector plus the previous action, with a Gaussian head (`min_std=0.05`).
- Push adds DAgger with a reactive expert; PickAndPlace adds RFT (K=12, paired same-seed sampling with a diversity guard) and is scored under both nominal and perturbed dynamics.

**Fresh-seed results** (episode-level bootstrap 95% CI)

| Task | Success | 95% CI | Held-out `back-right` |
|---|---:|---:|---:|
| FetchReach | **100.0%** (240/240) | [1.000, 1.000] | 30/30 |
| FetchPush BC | 87.5% (210/240) | [0.833, 0.917] | 60.0% (18/30) |
| FetchPush BC + DAgger | 88.8% (213/240) | [0.846, 0.925] | 76.7% (23/30) |
| FetchPickAndPlace (seed 0 BC) | **92.0%** (368/400) | [0.893, 0.945] | **98.0%** (49/50) |

Shared parser: **100%** composed accuracy on all 75 held-out (`back-right`) episodes across the three tasks.

The Push BC → DAgger change is **not detectable**: the paired test over the 240 shared episodes gives +1.3 pp [−3.3, +5.8] (17 vs 14 discordant). See the post-training block below for the paired method and the PickAndPlace result.

**Key ablation** (this one is decisive — disjoint intervals)

| PickAndPlace `back-right` | Success | 95% CI |
|---|---:|---:|
| Full language → parser → goal → policy | **49/50 = 98.0%** | [0.940, 1.000] |
| Language-derived goal vector zeroed | **7/50 = 14.0%** | [0.060, 0.240] |
| Parser accuracy in the no-goal run | 50/50 = 100% | — |

Removing the language-derived goal collapses success while the instruction is still parsed correctly. The policy is using the instruction-derived goal, not memorizing a trajectory.

**Post-training and robustness (PickAndPlace, 3 seeds, paired over shared eval seeds)**

| Policy | Nominal mean | Moderate mean | Nominal Δ vs BC (s0 / s1 / s2) | Moderate Δ vs BC (s0 / s1 / s2) |
|---|---:|---:|---:|---:|
| BC | 91.4% | 42.7% | base | base |
| + DAgger | 91.3% | 40.4% | +0.0 / −4.8 / +4.2 pp | −0.9 / −3.8 / −2.2 pp |
| + RFT | 94.4% | 47.7% | −0.6 / +7.8 / +1.8 pp | +11.0 / +7.2 / −3.2 pp |
| + DAgger then RFT | **97.5%** | **67.6%** | **+4.5 / +9.6 / +4.1 pp** | **+28.5 / +38.1 / +8.2 pp** |
| + RFT ×4 (control) | 96.1% | 55.9% | +1.2 / +9.9 / +2.9 pp | +17.2 / +19.0 / +3.4 pp |

The replicated positive result is **DAgger→RFT**, not DAgger alone: all six DAgger→RFT paired intervals vs BC exclude zero. DAgger by itself is mixed and negative under moderate perturbation. RFT alone does not replicate the old robustness claim: the seed-2 delta is −3.2 pp. The round-matched RFT×4 control is better than BC but weaker than DAgger→RFT under perturbation, so the ordering matters. On Push the paired DAgger effect remains +1.3 pp [−3.3, +5.8]: not detectable.

**ACT-style action chunking:** implemented and measured, but not better than BC here. The chunk-length curve is clear: `chunk=1 + history=4` reaches 79.6% on the full 800-episode seed-0 protocol, while `chunk=2/4/8/16` drops to 60/22.5/10/0% in the 10-per-relation pilot. Paired against BC, the best ACT-style configuration is −13.0 pp [−16.4, −9.6].

**ROS2 + ONNX closed loop:** WSL2 Ubuntu-24.04 + ROS2 Jazzy, minimal env/policy topic loop. FetchPickAndPlace `back-right`: 47/50 = 94%, observation→action latency p50 10.74 ms. Labelled as simulation integration, not real-robot deployment.

**Deployment**

ONNX Runtime CPU, batch 1, one thread, 500 runs: p50 **0.0217 / 0.0340 / 0.0220 ms** (Reach / Push / PickAndPlace, ≤1.21 MB each), PyTorch↔ONNX difference below 1e-7.

INT8 quantization: ~3.5× smaller, mixed latency, and a significant Reach regression (paired −5.0 pp [−7.9, −2.5], `left` 100%→60%) — per-direction validation is required. OpenVINO CPU/iGPU/NPU are all slower than ONNX Runtime CPU at this model scale.

**Boundaries:** simulation only, scripted demos, task-specific policies, one held-out relation, PickAndPlace post-training measured on 3 seeds, ACT-style ablation measured on seed 0, ROS2 minimal WSL2 closed loop measured on 50 episodes, while Reach/Push/INT8/no-goal remain smaller single-seed or seed-0 diagnostics. No real robot, sim2real or VLA claims.

**Links:** [README](../README.md) · [Full report](REPORT.md) · [Demo](demo.gif) · [Interactive demo](demo_interactive.gif) · [Project preview](demo_video.mp4) · [Evidence index](../results/manifest.json)
