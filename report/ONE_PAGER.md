# LangAct Local — One-Page Summary

**Question:** can a lightweight, locally trained policy follow spatial language without receiving the goal coordinates?

**Setup:** MuJoCo Fetch (state observations), three tasks, eight discrete spatial relations, CPU-only training.

**Key design choices**

- `desired_goal` / `achieved_goal` are masked from the policy; the goal enters only through the instruction.
- A fixed discrete goal grid makes the instruction sufficient to identify the target.
- A shared compositional parser predicts depth (`front/center/back`) and horizontal (`left/center/right`) separately, then composes the relation.
- The BC policy receives the parser-derived goal vector and the previous action; Gaussian head with `min_std=0.05`.
- Push adds DAgger with a reactive expert.

**Fresh-seed results**

| Task | Success | Held-out `back-right` |
|---|---:|---:|
| FetchReach | **100.0%** (240/240) | 30/30 |
| FetchPush BC | 87.5% (210/240) | 60.0% (18/30) |
| FetchPush BC + DAgger | **88.8%** (213/240) | **76.7%** (23/30) |
| FetchPickAndPlace | **92.0%** (368/400) | **98.0%** (49/50) |

Shared parser: **100%** composed accuracy on all 75 held-out (`back-right`) episodes across the three tasks.

**Key ablation**

| PickAndPlace `back-right` | Success |
|---|---:|
| Full language → parser → goal → policy | **49/50 = 98.0%** |
| Language-derived goal vector zeroed | **7/50 = 14.0%** |
| Parser accuracy in the no-goal run | 50/50 = 100% |

Removing the language-derived goal collapses success while the instruction is still parsed correctly. The policy is using the instruction-derived goal, not memorizing a trajectory.

**Deployment**

ONNX Runtime CPU, batch 1, one thread, 500 runs:

| Task | Params | ONNX size | p50 | p95 |
|---|---:|---:|---:|---:|
| Reach | 89.8k | 0.343 MB | 0.0217 ms | 0.0345 ms |
| Push (DAgger) | 317.9k | 1.209 MB | 0.0340 ms | 0.0415 ms |
| PickAndPlace | 93.8k | 0.358 MB | 0.0220 ms | 0.0347 ms |

INT8 quantization: ~3.5× smaller, but latency is mixed and Reach `left` drops from 100% to 60%; per-direction validation is required.

**Boundaries:** simulation only, scripted demos, task-specific policies, one held-out relation, no real robot / sim2real / VLA. Push `back-right` remains the weakest case.

**Links:** [README](../README.md) · [Full report](REPORT.md) · [Demo](demo.gif) · [Fresh results](../results/pick_place_fresh_eval.json) · [ONNX benchmark](../results/deploy/benchmark.json)
