# Reproducibility package

**Degradation, Dependence and Conditional Robustness: Self-Supervised Tabular Learning Under Missing Data**

This repository contains the complete experiment runners, per-cell configuration and seed
derivation, the per-run result files, and a single aggregation script that reproduces every table
and statistic reported in the paper. No proprietary data are used: the eight benchmark datasets are
public (TabZilla suite, drawn from the UCI Machine Learning Repository and OpenML), and every
missing-data condition is generated synthetically from them by the deterministic procedures in the
code, so any reader can regenerate the exact inputs.

## Layout

```
code/
  cv_seed_experiments.py            base module: model classes (VIME, SCARF, SubTab), dataset loaders, seed helpers
  cv_seed_fixed.py                  leakage-safe + rate-calibrated confirmatory runner  -> Tables 3-6
  revision_saint_ssl_leakagesafe.py SAINT-style transformer-SSL arm (per-fold, leakage-safe) -> Table 9
  revision_label_sweep.py           label-availability sweep (5%-100% labels)           -> Section 4.15
  revision_pca_convergence.py       PCA dimensionality-matched raw control + SAINT/Vehicle convergence
  aggregate_tables.py               reads results/ and prints every table + statistic in the paper
results/
  cv_seed_fixed.csv                 3,840 per-fold rows: 8 datasets x 4 conditions x 3 seeds x 5 folds (raw / SSL / supervised arms)
  saint_ssl_leakagesafe.csv         1,440 per-fold rows: SAINT-style transformer-SSL arm
  label_sweep.csv                   label-availability sweep per-fold rows
  pca_control.csv                   PCA-32 raw-feature control per-fold rows
  saint_vehicle_convergence.csv     SAINT-style transformer on Vehicle at 10/25/50/100/200 epochs
  stage_one_all_experiments.csv     exploratory stage-one log (single 80/20 split) behind Tables 2 and 7
```

## Protocol (summary)

- **Leakage-safe.** Median/zero imputation, standardisation and self-supervised pretraining are fit
  on each training fold only and applied to the held-out fold; raw features use the same per-fold
  scaling. The stage-one exploratory benchmark (used only for Tables 2 and 7) fit these on the full
  matrix; the confirmatory stage corrects this.
- **Rate-calibrated missingness.** MCAR is exact by construction; for MAR and MNAR the logistic
  driver's bias is solved by bisection so every mechanism reaches the same 30% realised rate on the
  encoded matrix.
- **Dataset as the independent unit.** Headline comparisons use dataset-level paired Wilcoxon
  signed-rank tests (n = 8) with Holm correction; seed/fold spread is reported as within-dataset
  standard deviation, not as independent evidence.
- **Seeds** 42, 123, 2024; **5-fold** stratified cross-validation; downstream classifiers Random
  Forest (100 trees), Logistic Regression (max-iter 1000), Gradient Boosting (100 estimators).
- The SAINT-style transformer encoder (dimension 16, 1 layer, 2 heads, NT-Xent) is pretrained for 50
  epochs. For CPU tractability, on the three largest datasets (adult, shuttle, jungle_chess) its
  pretraining uses a random subsample of up to 5,000 training-fold rows; all downstream classifiers
  use the full labelled fold. This affects only the transformer's pretraining, not the raw or
  supervised arms.

## Reproduce the tables

With the bundled result files (no GPU, seconds):

```
pip install -r requirements.txt
python code/aggregate_tables.py
```

This prints the overall SSL benefit (Table 3), the per-classifier benefit with Holm correction
(Table 5), the rate-matched mechanism comparison (Table 6), the redundancy correlations, the
SAINT-style transformer results (Table 9), the label-availability sweep (Section 4.15), the PCA
dimensionality-matched control and the Vehicle convergence curve.

## Regenerate the raw result files (optional, long)

Each runner writes incrementally and is resumable. Paths inside the runners point at the original
working tree; adjust the output paths or run them from a copy of that tree. On CPU the confirmatory
run takes roughly a day; the SAINT-style run about half a day.

```
python code/cv_seed_fixed.py                      # -> cv_seed_fixed.csv
python code/revision_saint_ssl_leakagesafe.py     # -> saint_ssl_leakagesafe.csv
python code/revision_label_sweep.py               # -> label_sweep.csv
python code/revision_pca_convergence.py           # -> pca_control.csv, saint_vehicle_convergence.csv
```

## Headline results

- Self-supervised learning shows **no reliable benefit over raw features**: pooled mean -0.50 pp,
  dataset-level Wilcoxon p = 0.84 (MLP-based methods); -1.98 pp in the fully observed condition.
- Outcome depends on the downstream classifier (LR +1.46 pp, RF -1.30 pp, GB -1.66 pp) but no
  per-classifier difference survives Holm correction.
- At matched representation size (PCA-32 raw) the self-supervised and raw arms are statistically
  indistinguishable (+0.6 pp, p = 0.31).
- Once mechanisms are rate-matched the earlier MNAR "paradox" does not survive (median +0.20 pp,
  p = 0.95); it was substantially an artifact of unequal realised corruption.
- The SAINT-style transformer behaves like the MLP encoders (Table 9 mean -5.46 pp Standard,
  p = 0.078); its Vehicle collapse is under-training, recovering from 34.4% to 71.5% with longer
  training.
