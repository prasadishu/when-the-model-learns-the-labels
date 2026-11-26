# When the Model Learns the Label — analysis code

Code that regenerates **every number, table and figure** in the manuscript *"When the Model Learns the Label: A Machine
Learning Audit of Outcome-Circularity in Chronic Kidney and Cardiovascular Disease Risk Stratification for NAFLD"*
and its Supplementary Material (TRIPOD+AI item 18f).

## What is here

| Path | Purpose |
|---|---|
| `src/config.py` | Every constant (seed, folds, bootstrap size, panels, hyper-parameters) |
| `src/data.py` | Loading, feature panels, fold-safe preprocessing |
| `src/cvd_staging.py` | **Numeric CVD staging algorithm** (points + cut-offs) reconstructed from the verbal criteria |
| `src/models.py` | Six classical models + cross-validation driver |
| `src/tabnet_dt.py` | TabNet-family models (PyTorch): DT-XTabNet with Attention Divergence Regularisation, independent TabNets, Shared-Trunk TabNet, Shared-Bottom MLP |
| `src/stats_utils.py` | AUC, BCa bootstrap, DeLong test, paired bootstrap, NRI/IDI, calibration, decision curves |
| `scripts/01_staging_and_cohort.py` | Cohort checks, CKM identity, CVD staging reconstruction and its agreement with the recorded labels |
| `scripts/02_benchmark.py` | Six classical models x feature sets x outcomes (Table 1, Supplementary Table S2) |
| `scripts/03_audit_and_secondary.py` | Overlap audit (Table 2, S3), DeLong, reclassification (S4), subgroups (S5), calibration (S6), decision curves, correlations |
| `scripts/04_deep_learning.py` | TabNet-family benchmark, lambda sweep (S7), attention-vs-SHAP check |
| `scripts/05_make_figures.py` | Figures 1-4 and Supplementary Figures S1-S2 |
| `results/` | All generated tables (CSV/JSON) used in the manuscript |
| `figures/` | Generated figures |

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh            # uses data/NAFLD_analysis_minimal.csv (about 35 minutes on one CPU core: the classical models and statistics take about 3 minutes, the five-seed deep-learning step about 26 minutes)
```

### Reproducibility notes

- Classical models, statistics and figures are deterministic: every number in Tables 1-2 and Supplementary Tables S1, S3-S6, S9 is reproduced exactly.
- Deep-learning results are **means over five independent training seeds** (`DL_SEEDS=5` in `src/config.py`; folds are fixed). Neural-network training is not bit-reproducible across hardware, Python and library builds, so `06_verify_manuscript.py` checks these rows within max(0.005, 1.5 x seed-to-seed SD) of the manuscript values; seed-to-seed SDs are in `results/04_deep_learning.csv` and per-seed values in `results/04_deep_learning_per_seed.csv`.
- Tested with Python 3.12 (reference run) and 3.14 (single-seed run; neural single-seed values differed by up to 0.02 AUC, as expected).

`scripts/06_verify_manuscript.py` is the last step: it compares every headline number in the manuscript (Tables 1-2, Supplementary Tables S6 and S9, deep-learning results, Figure 3 importance shares) with the regenerated files in `results/` and stops with an error on any difference. Figures are written to `figures/` (Figure 1-4, S1-S2).

## Data

`data/NAFLD_analysis_minimal.csv` holds only what the pipeline reads: a random study ID, the three outcome labels and 47 candidate predictors (1,500 rows, 51 columns; `data/data_dictionary.csv`). It was built by `scripts/00_prepare_data.py` from the original workbook; all other sheets, columns, notes and the original patient ID were removed. `NAFLD_US` is constant ("Yes") and is dropped automatically, leaving 46 predictors (35 continuous, 11 categorical).

## CVD staging algorithm (summary)

`CVD_Stage` was assigned from verbal criteria; no numeric algorithm existed. `src/cvd_staging.py` expresses them as a points
score (diabetes 3, hypertension 2, dyslipidaemia 1, metabolic syndrome 1, organ damage 2, +1 per other risk factor) with
cut-offs 6 / 8 / 9 / 11 for stages 1 / 2 / 3 / 4. It reproduces the recorded stage exactly in 44.4% of patients (81.7% within
one stage; 75.5% for the Stage >= 3 outcome used in the models). It is a reconstruction: weights are judgement-based and the
cut-offs were fitted to the recorded labels (they were identical in every cross-validation fold).

## Licence

MIT (see `LICENSE`). If you reuse the code, please cite the manuscript.
