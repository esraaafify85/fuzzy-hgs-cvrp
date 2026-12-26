# Fuzzy-HGS

Code and data for the paper **"Interpretable Fuzzy Parameter Control Improves a State-of-the-Art Hybrid Genetic Search for the Capacitated Vehicle Routing Problem"** (E. A. Afify, *Information*, MDPI).

Fuzzy-HGS adds a nine-rule zero-order Takagi–Sugeno controller to the hybrid genetic search (HGS) of [PyVRP](https://github.com/PyVRP/PyVRP) 0.10.1. Every 50 iterations the controller reads population diversity and recent improvement and sets the tournament size *k* and the minimum parent distance *lb* used in parent selection. All other HGS components are unchanged.

## Contents

| File | Description |
|---|---|
| `fuzzy_hgs.py` | Implementation of HGS, Fuzzy-HGS (expert rules), Tuned Fuzzy-HGS and Static-HGS, and all experiments (Code S1) |
| `fuzzy_hgs_colab.ipynb` | Google Colab notebook that runs all experiments in order |
| `data/results_original.csv` | All 480 runs of the original experiment (incl. OR-Tools) |
| `data/results_revision.csv` | Replication, static baseline, profile and iteration-limited runs |
| `data/results_seeds10.csv`, `data/results_seeds20.csv` | Iteration-limited runs with seeds 5–9 and 10–19 |
| `data/results_extra.csv` | Ablation (single-input controllers) and 3x time-limit runs |
| `data/traces.csv` | Controller traces used for the convergence and dynamics figures |
| `data/static_grid.json` | Grid search for Static-HGS on X-n214-k11 |
| `fuzzy_hgs_round2.py` | Second-round experiments (Section 5.4 of the paper): re-tuning, *k*-only and *lb*-only variants, budget-scaled window, selection diagnostics |
| `fuzzy_hgs_round2.ipynb` | Colab notebook for the second-round experiments |
| `data/results_round2.csv` | All 810 second-round runs (iteration-limited, seeds 0–4), with parent-selection diagnostics per run |
| `data/tuned2_A.json`, `tuned2_B.json`, `tuned2_C.json` | Rule bases from re-tuning on X-n214-k11, X-n251-k28 and X-n322-k28 (A retained the expert rules), with the tuning history |

## Quick start

```bash
pip install pyvrp==0.10.1 pandas scipy
python fuzzy_hgs.py download     # CVRPLIB X instances
python fuzzy_hgs.py smoke        # short check
python fuzzy_hgs.py run --exp iterlimit --jobs 2
python fuzzy_hgs.py analyse
```

Instances are downloaded from the [HGS-CVRP repository](https://github.com/vidalt/HGS-CVRP), which redistributes the CVRPLIB X set (Uchoa et al., 2017). Time-limited runs depend on hardware; iteration-limited runs are deterministic for a given seed and PyVRP version.

## Second-round experiments

```bash
python fuzzy_hgs_round2.py download
python fuzzy_hgs_round2.py run --exp diag    --jobs 2   # selection diagnostics (60 runs)
python fuzzy_hgs_round2.py run --exp konly   --jobs 2   # k adapted, lb fixed at 0.1 (150 runs)
python fuzzy_hgs_round2.py run --exp lbonly  --jobs 2   # lb adapted, k fixed at 2 (150 runs)
python fuzzy_hgs_round2.py run --exp wnorm   --jobs 2   # window W = 0.2 x iteration budget (150 runs)
python fuzzy_hgs_round2.py tune --rep A                  # re-tuning (also B, C)
python fuzzy_hgs_round2.py run --exp tunerep --jobs 2   # test the re-tuned controllers
```

The re-tuning uses an iteration budget (10 (1+1)-ES iterations, 2 seeds, 1000 HGS iterations per run) so that it does not depend on machine speed. Because tuning on X-n214-k11 (repeat A) returned the expert rules, whose test results are already in `data/results_revision.csv`, only repeats B and C were run in `tunerep` (300 runs).

## Citation

Afify, E. A. Interpretable Fuzzy Parameter Control Improves a State-of-the-Art Hybrid Genetic Search for the Capacitated Vehicle Routing Problem. *Information* (2026).

## License

MIT
