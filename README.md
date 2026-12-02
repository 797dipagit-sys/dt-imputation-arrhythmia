# Diffusion-Transformer imputation for cardiac arrhythmia data

Code and results for the paper *A Diffusion-Transformer Imputer for Cardiac Arrhythmia Data: A Leakage-Free Comparative Evaluation Against Traditional, Machine Learning and Deep Learning Methods* (D. Das and M. Nayak).

Thirteen imputation methods are compared on the UCI Cardiac Arrhythmia dataset (452 records, binary disease label) under MCAR, MAR and MNAR missingness at 10–60%. Imputation quality is measured on masked cells with known ground truth; diagnostic utility with a Random Forest classifier under 5-fold stratified cross-validation.

## Main results

| | Value |
| --- | --- |
| Lowest reconstruction error | Tree ensembles (XGBoost-proxy, Random Forest, MissForest); Friedman p = 3.8 × 10⁻³⁷ |
| Spread of downstream accuracy across 13 methods | 1.1 percentage points (0.748–0.759) |
| Diffusion-Transformer accuracy | 0.756 ± 0.046, 4th of 13; not significantly different from MICE, Transformer or Autoencoder |
| Ablation | Attention lowers RMSE by 0.37 (p < 0.001); diffusion adds no accuracy over a plain Transformer (p = 0.67) |

## Repository layout

```
run_all.py                 reproduce everything (experiments, statistics, figures)
src/
  data.py                  loads arrhythmia.data and rebuilds the 279 attribute names
  missingness.py           MCAR / MAR / MNAR generators
  imputers.py              13 imputers + DT-noAttention ablation
  evaluation.py            RMSE, MAE, NRMSE, classification metrics
  pipeline.py              leakage-free protocol (feature selection inside each training fold)
  explain.py               permutation importance of the downstream classifier
  analyze.py               mean ± s.d., Friedman, Nemenyi, Wilcoxon (Holm), ablation, breakdowns
  make_figures.py          Figures 1, 2, 3, 5, 6
results/
  results_merged.csv       fold-level results used for every table in the paper
  stats/                   statistical tables produced by analyze.py
  feature_importance_leakfree.csv
  raw_colab/               the two raw files as produced in Google Colab
  original_submission/     results of the first submission (see note below)
figures/                   Figures 1–6 (PNG 300 dpi; PDF where available)
notebooks/colab_quickstart.ipynb
data/README.md             how to obtain the dataset
```

## Reproducing the results

1. Download `arrhythmia.data` from the [UCI repository](https://archive.ics.uci.edu/dataset/5/arrhythmia) into `data/` (see `data/README.md`).
2. Install dependencies: `pip install -r requirements.txt`
3. Run:

```bash
python run_all.py --quick           # ~7 min smoke test (MCAR, 10% only)
python run_all.py                   # full experiment, ~2–3 h on CPU; resumable
python run_all.py --analyze-only    # tables and figures from the saved results
```

The full run writes `results/results_merged.csv`. It checkpoints after every fold, so an interrupted run continues where it stopped when restarted. In Google Colab, use `notebooks/colab_quickstart.ipynb`.

Seeds: 42 for imputers, cross-validation and classifiers; 1 for the missingness masks.

## Protocol

For every mechanism × rate × fold: missingness is injected into the complete 452 × 261 matrix; the 40 features are selected by ANOVA F-test on the training fold only; each imputer fills the fold's training and test rows using feature values only (never labels); a Random Forest (150 trees, depth 8) is trained on the training fold and evaluated on the held-out fold.

## Implementation notes

All methods use NumPy and scikit-learn only. The deep-learning methods are lightweight re-implementations, not the original architectures:

- **VAE**: stochastic bottleneck without a KL-divergence term.
- **GAIN**: mask-conditioned generator without a discriminator or adversarial loss.
- **Transformer** and **Diffusion-Transformer**: parameter-free attention (softmax of the feature correlation matrix), no learned query/key/value projections.
- **Diffusion-Transformer**: one denoising step per round (12 rounds), linear noise schedule β = 0.001–0.2 over 10 steps; denoiser MLP 2 × 96, Adam, learning rate 0.008.
- **XGBoost-proxy**: scikit-learn GradientBoostingRegressor, not the XGBoost library.

## Note on the first submission

`results/original_submission/` holds the results reported in the first submission. Those experiments selected features on all 452 records before cross-validation (test-label leakage), and the Diffusion-Transformer did not pass its attention context to the denoiser. Both errors are corrected here; the old Diffusion-Transformer is kept as the `DT-noAttention` ablation.

## Data licence and citation

The UCI Arrhythmia dataset is by H. Guvenir, B. Acar, H. Muderrisoglu and R. Quinlan (1997), licensed CC BY 4.0, doi:10.24432/C5BS32. It is not redistributed here.

## Licence

Code: MIT (see `LICENSE`). Please cite this work using `CITATION.cff`.
