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

**Phase 1 verdict:** C1/C2 Partially reproduced (multi-seed mean RMSE 15.15 ± 0.11, 95% CI [14.87, 15.43]; paper ~12–13). C3 **Not reproduced — reversed**: CatBoost (14.38) significantly beats the simple-average ensemble (14.82), Wilcoxon p = 0.0283.
**Phase 2 verdict (strict, pre-registered criteria):** **Not replicated** in both settings — transfer RMSE 48.23, retrain RMSE 31.82 ± 0.27 (95% CI [31.16, 32.48]). The retrained model retains predictive skill (MAE 26.13), reported as nuance, not as a softer label. See final report, Discussion.

## Multi-seed results (3 seeds: 1, 42, 123)

| Dataset | Mean RMSE | SD | 95% CI |
|---|---|---|---|
| FD001 | 15.15 | 0.11 | [14.87, 15.43] |
| FD004 (retrain) | 31.82 | 0.27 | [31.16, 32.48] |

## Deviation Log

| Date | Change | Reason |
|---|---|---|
| Setup | Zenodo mirror for data | NASA official site unavailable |
| Setup | Faithful re-implementation | Original author code not released |
| Phase 2 | FD004 instead of N-CMAPSS | N-CMAPSS unavailable; FD004 provides domain shift |

## Citation

If you use this reproduction, please cite the original paper:
> Özcan, H. (2025). Interpretable ensemble remaining useful life prediction enables dynamic maintenance scheduling for aircraft engines. *Scientific Reports*, 15, 39795. https://doi.org/10.1038/s41598-025-23473-2
