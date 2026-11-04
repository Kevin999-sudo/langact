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
| FetchPickAndPlace | **92.0%** (368/400) | [0.893, 0.945] | **98.0%** (49/50) |

Shared parser: **100%** composed accuracy on all 75 held-out (`back-right`) episodes across the three tasks.

The Push BC → DAgger change is **not detectable**: the paired test over the 240 shared episodes gives +1.3 pp [−3.3, +5.8] (17 vs 14 discordant). See the post-training block below for the paired method and the PickAndPlace result.

**Key ablation** (this one is decisive — disjoint intervals)

| PickAndPlace `back-right` | Success | 95% CI |
|---|---:|---:|
| Full language → parser → goal → policy | **49/50 = 98.0%** | [0.940, 1.000] |
| Language-derived goal vector zeroed | **7/50 = 14.0%** | [0.060, 0.240] |
| Parser accuracy in the no-goal run | 50/50 = 100% | — |

Removing the language-derived goal collapses success while the instruction is still parsed correctly. The policy is using the instruction-derived goal, not memorizing a trajectory.

**Post-training and robustness (PickAndPlace, seed 0, paired over shared eval seeds)**

| Policy | Nominal | Paired Δ vs BC | Moderate | Paired Δ vs BC (moderate) |
|---|---:|---:|---:|---:|
| BC | 92.0% | — | 54.0% | — |
| + RFT | 91.0% | −1.0 pp [−5.0, +3.0] | **64.0%** | **+10.0 pp [+4.0, +16.3]** |
| + DAgger | 43.0% | **−49.0 pp [−54.3, −43.5]** | 12.8% | −41.3 pp [−47.0, −35.5] |
| + DAgger then RFT | **98.5%** | **+6.5 pp [+3.8, +9.5]** | 24.0% | −30.0 pp [−36.0, −23.8] |
| Reactive expert | 100.0% | — | 93.8% | +39.8 pp [+34.3, +45.3] |

RFT is neutral on nominal accuracy but **+10 pp under perturbation** — a robustness mechanism, not an accuracy mechanism. DAgger currently *hurts* PickAndPlace even though its teacher scores 400/400; a 5-epoch control recovers 79%, so the damage tracks fine-tuning intensity and the recipe is being retuned. DAgger-then-RFT is the sharpest and the most brittle (98.5% nominal / 24.0% moderate), and a round-matched control (BC + RFT ×4, no DAgger = 92.8%, +0.8 pp [−2.5, +4.0]) rules out "just more fine-tuning" — precision and survivability are genuinely trading off. On Push the paired DAgger effect is +1.3 pp [−3.3, +5.8]: not detectable. The closed-loop scripted expert loses 6 points under perturbation while BC loses 38 — the fragility is in the learned policy. All post-training numbers are seed 0 pending the 3-seed grid.

**Deployment**

ONNX Runtime CPU, batch 1, one thread, 500 runs: p50 **0.0217 / 0.0340 / 0.0220 ms** (Reach / Push / PickAndPlace, ≤1.21 MB each), PyTorch↔ONNX difference below 1e-7.

INT8 quantization: ~3.5× smaller, mixed latency, and a significant Reach regression (paired −5.0 pp [−7.9, −2.5], `left` 100%→60%) — per-direction validation is required. OpenVINO CPU/iGPU/NPU are all slower than ONNX Runtime CPU at this model scale.

**Boundaries:** simulation only, scripted demos, task-specific policies, one held-out relation, post-training measured on seed 0. No real robot, sim2real or VLA claims.

**Links:** [README](../README.md) · [Full report](REPORT.md) · [Demo](demo.gif) · [Interactive demo](demo_interactive.gif) · [Evidence index](../results/manifest.json)
