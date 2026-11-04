Grid rendered from `manifest.json` (git commit `83ff244c`), bootstrap 20000 resamples.

### Nominal dynamics

| Configuration | seed 0 | seed 1 | seed 2 | mean | paired Δ vs BC | held-out `back-right` |
|---|---:|---:|---:|---:|---:|---:|
| BC | 741/800 = 92.6% | 695/800 = 86.9% | 758/800 = 94.8% | 91.4% over 3 seeds | base / base / base pp | s0: 99/100, s1: 95/100, s2: 96/100 |
| + DAgger | 741/800 = 92.6% | 657/800 = 82.1% | 792/800 = 99.0% | 91.3% over 3 seeds | +0.0 / -4.8 / +4.2 pp | s0: 97/100, s1: 81/100, s2: 95/100 |
| + RFT | 736/800 = 92.0% | 757/800 = 94.6% | 772/800 = 96.5% | 94.4% over 3 seeds | -0.6 / +7.8 / +1.8 pp | s0: 93/100, s1: 100/100, s2: 97/100 |
| + DAgger then RFT | 777/800 = 97.1% | 772/800 = 96.5% | 791/800 = 98.9% | 97.5% over 3 seeds | +4.5 / +9.6 / +4.1 pp | s0: 99/100, s1: 99/100, s2: 98/100 |
| + RFT x4 (control) | 751/800 = 93.9% | 774/800 = 96.8% | 781/800 = 97.6% | 96.1% over 3 seeds | +1.2 / +9.9 / +2.9 pp | s0: 94/100, s1: 98/100, s2: 97/100 |

`paired Δ vs BC` is listed per seed in percentage points; every value carries a bootstrap 95% interval and discordant-pair counts in `results/manifest.json`.

### Moderate dynamics

| Configuration | seed 0 | seed 1 | seed 2 | mean | paired Δ vs BC | held-out `back-right` |
|---|---:|---:|---:|---:|---:|---:|
| BC | 410/800 = 51.2% | 394/800 = 49.2% | 220/800 = 27.5% | 42.7% over 3 seeds | base / base / base pp | s0: 56/100, s1: 50/100, s2: 26/100 |
| + DAgger | 403/800 = 50.4% | 364/800 = 45.5% | 202/800 = 25.2% | 40.4% over 3 seeds | -0.9 / -3.8 / -2.2 pp | s0: 50/100, s1: 32/100, s2: 22/100 |
| + RFT | 498/800 = 62.3% | 452/800 = 56.5% | 194/800 = 24.2% | 47.7% over 3 seeds | +11.0 / +7.2 / -3.2 pp | s0: 61/100, s1: 49/100, s2: 17/100 |
| + DAgger then RFT | 638/800 = 79.8% | 699/800 = 87.4% | 286/800 = 35.8% | 67.6% over 3 seeds | +28.5 / +38.1 / +8.2 pp | s0: 83/100, s1: 80/100, s2: 31/100 |
| + RFT x4 (control) | 548/800 = 68.5% | 546/800 = 68.2% | 247/800 = 30.9% | 55.9% over 3 seeds | +17.2 / +19.0 / +3.4 pp | s0: 66/100, s1: 64/100, s2: 22/100 |

`paired Δ vs BC` is listed per seed in percentage points; every value carries a bootstrap 95% interval and discordant-pair counts in `results/manifest.json`.
