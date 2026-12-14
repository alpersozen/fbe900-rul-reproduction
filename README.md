# FBE900 Term Project: Reproduction & Replication of a Defence-Industry Study

**Paper:** *Interpretable ensemble remaining useful life prediction enables dynamic maintenance scheduling for aircraft engines* (Scientific Reports, 2025)
**Application domain:** Aerospace / defence — predictive maintenance of aircraft (turbofan) engines
**Datasets:** NASA C-MAPSS — FD001 (Phase 1: reproduction), FD004 (Phase 2: replication)

---

## Project Structure

```
fbe900-rul-reproduction/
├── README.md                  ← this file
├── rul_reproduction.py        ← full pipeline (data → features → models → evaluation)
├── requirements.txt           ← Python dependencies
└── results/
    └── rul_prediction_results.png   ← prediction scatter plots (Fig. 1)
```

## Quick Start (Google Colab)

```bash
# 1. Download data (NASA site unavailable → Zenodo mirror)
!wget https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1 -O cmapss.zip
!unzip -q cmapss.zip -d ./CMAPSS

# 2. Install dependencies
!pip install lightgbm xgboost catboost -q

# 3. Run the full pipeline
!python rul_reproduction.py
```

## Method Summary

| Component | Choice |
|---|---|
| Feature selection | 14/21 sensors (constant sensors 1,5,6,10,16,18,19 removed) |
| Windowing | 30-cycle sliding window; step=5 (train), last window (test) |
| Features per sensor | mean, std, min, max, last, slope, change, recent_diff |
| Target | Piecewise-linear RUL, capped at 130 cycles |
| Models | LightGBM, XGBoost, CatBoost + simple-average ensemble |

## Results

| Model | FD001 RMSE (Phase 1) | FD004 RMSE (Phase 2) | Degradation |
|---|---|---|---|
| LightGBM | 15.28 | 31.84 | +108% |
| XGBoost | 15.37 | 31.57 | +105% |
| CatBoost | **14.38** | 31.72 | +120% |
| Ensemble | 14.82 | **31.55** | +113% |

**Phase 1 verdict:** Partially reproduced (paper reports RMSE ~12–13; ours 14.38–15.37, within tolerance ±2.5 of ensemble claim).
**Phase 2 verdict:** Partially replicated — domain shift (6 operating conditions, 2 failure modes vs. 1/1 in FD001) roughly doubles RMSE.

## Deviation Log

| Date | Change | Reason |
|---|---|---|
| Setup | Zenodo mirror for data | NASA official site unavailable |
| Setup | Faithful re-implementation | Original author code not released |
| Phase 2 | FD004 instead of N-CMAPSS | N-CMAPSS unavailable; FD004 provides domain shift |

## Citation

If you use this reproduction, please cite the original paper:
> Huang et al. (2025). Interpretable ensemble remaining useful life prediction enables dynamic maintenance scheduling for aircraft engines. *Scientific Reports*.
