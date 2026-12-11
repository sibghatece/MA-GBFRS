# MA-GBFRS: Margin-Aware Granular-Ball Fuzzy Rough Sets for Feature Selection Under Label Noise

This repository holds the code, data and results for MA-GBFRS and its parameter-free variant MA-GBFRS-PF.
Both are fuzzy rough set feature selectors built on granular-ball fuzzy rough sets (GBFRS, Xia et al.).
MA-GBFRS makes two changes to GBFRS:

- **M (measure):** the lower approximation uses a radius-purity margin, p_t d_st / (d_st + r_s + r_t), between a ball and the nearest ball of another class.
- **S (stopping):** the greedy forward search runs over the full path and keeps the prefix with the highest dependency, instead of stopping at the first step that brings no gain.

MA-GBFRS-PF also removes the purity threshold T. It estimates T as one minus the leave-one-out 5-NN label disagreement of the training data, and splits a granular ball only when a one-sided binomial test finds its purity significantly below that estimate.

Every comparison is reported under two protocols:

- **Optimistic:** each method's parameter is the grid value with the best mean test accuracy, the rule used in the GBFRS, HANDI and FNRS papers.
- **Leakage-free:** each parameter is tuned by inner 3-fold cross-validation on the noisy training fold, and accuracy is measured on the clean test fold.

## Method names and run keys

The result files use the run keys below. The figures and tables use the names in the first column.

| Name | Run key | Code |
|---|---|---|
| MA-GBFRS | `MS_tunedT` | `proposed_lib.VARIANTS["GT_Mratio_Spath"]` |
| MA-GBFRS-PF | `Proposed` | `proposed_lib.VARIANTS_G2["Gestbin_Mratio_Spath"]` |
| GBFRS (as printed in the paper) | `GBFRS` | `proposed_lib.VARIANTS["GT_Mpaper_Sfirst"]` |
| GBFRS (released code) | `GBFRS_code` | `gbfrs_lib.gbfrs_code_reduce` |
| FNRS, HANDI, FAR_FIE, FS_NDEM, FRDMAR, FRFS | same names | `baselines_lib.py` |
| All features | `ALL` | kNN on all features |
| Gest, Gsigov | `Gest`, `Gsigov` | other noise-adaptive granulations (ablation) |

## Mean accuracy over 9 datasets and 7 noise levels (%)

| Method | Optimistic | Leakage-free |
|---|---|---|
| MA-GBFRS | 78.23 | 77.29 |
| MA-GBFRS-PF | 77.10 | 77.10 |
| GBFRS | 75.36 | 73.27 |

All per-dataset results, ranks and statistical tests are in `results/` and `assets/`.

## Installation

Python 3.10 or later; the results were produced with Python 3.13.

```
pip install -r requirements.txt
```

## Data

The nine benchmark datasets are in `data/`; wdbc is loaded from scikit-learn. Sources and licences are listed in `data/README.md`. Rows are de-duplicated as in the released GBFRS code. Label noise is added to the training labels only, at 0, 5, 10, 15, 20, 25 and 30 %.

## Reproducing the results

All scripts are in `code/` and are run from that folder. They read from `data/` and write to `results/`, so the paths do not need changing.

**Tables and figures from the saved fold-level results (a few minutes):**

```
cd code
python summarise_ablation.py
python summarise_g2.py dev
python summarise_g2.py confirm
python summarise_final.py
python summarise_both.py
python summarise_extra.py
python gbfrs_summarise.py
python make_assets.py
python make_supplementary.py
```

**Full re-run of the experiments.** This takes far longer than the summaries. Each run is resumable: finished jobs are kept in `jobs/` and skipped on restart. Set `NJOBS` to the number of parallel workers.

```
cd code
python gbfrs_experiments.py A                 # GBFRS reproduction, authors' protocol
SHUFFLE=1 python gbfrs_experiments.py A       # same with shuffled folds
python gbfrs_experiments.py B                 # GBFRS reproduction, leakage-free protocol
python run_proposed.py                        # development folds: ablation of M and S
python run_g2.py dev                          # development folds: granulation variants
python run_g2.py confirm                      # confirmation folds: granulation variants
NJOBS=4 python run_final.py                   # leakage-free comparison, 13 methods
python run_final.py collect
NJOBS=4 python run_optimistic.py              # optimistic comparison, every grid value
python run_optimistic.py collect
```

Then run the summary commands above. The development folds (`run_proposed.py`, `run_g2.py dev`) are separate from the confirmation folds used for all reported comparisons (seed 777). `results/g2_primary_choice.txt` records the granulation chosen on the development folds before the confirmation run.

## Repository layout

```
code/      method, baselines, experiment and summary scripts
data/      benchmark datasets and the accuracies printed in Table II of the GBFRS paper
results/   fold-level results (*_folds.csv, *_runs.csv) and summary tables (Table_*.csv)
assets/    figures (TIFF, SVG, PNG) and tables of the paper, made by make_assets.py,
           and Supplementary_Material.docx, made by make_supplementary.py
```

| Script | What it does |
|---|---|
| `gbfrs_lib.py` | Data loaders, label-noise routine, granular-ball generation, GBFRS selectors |
| `proposed_lib.py` | The M and S changes, the noise-adaptive granulations and MA-GBFRS / MA-GBFRS-PF |
| `baselines_lib.py` | FNRS, HANDI, FAR_FIE, FS_NDEM and FRDMAR written from the original papers; FRFS from fuzzy-rough-learn |
| `gbfrs_experiments.py`, `gbfrs_summarise.py` | Reproduction of GBFRS |
| `run_proposed.py`, `summarise_ablation.py` | Ablation of M and S |
| `run_g2.py`, `summarise_g2.py` | Granulation variants on development and confirmation folds |
| `run_final.py`, `summarise_final.py` | Leakage-free comparison |
| `run_optimistic.py`, `summarise_both.py` | Optimistic comparison and both protocols side by side |
| `summarise_extra.py` | Optimistic W/T/L of MA-GBFRS and the 25-30 % noise comparison |
| `make_assets.py` | Figures and tables |
| `make_supplementary.py` | One Word file with Figs. S1-S6 and Tables S1-S16 |

## Acknowledgements

GBFRS is the work of S. Xia, X. Lian, B. Sang, G. Wang and X. Gao ("GBFRS: Robust Fuzzy Rough Sets via Granular-ball Computing", arXiv:2501.18413). Their code is at https://github.com/lianxiaoyu724/GBFRS. The label-noise routine, the purity-threshold granular-ball generation and `gbfrs_code_reduce()` in `gbfrs_lib.py` follow that released code so that GBFRS is compared as its authors ran it; these parts remain the work of the GBFRS authors. The interpretation choices made for each baseline are listed in the header of `baselines_lib.py`.

## Citation

If you use this code, please cite the accompanying paper. Citation details: [to be added].

## Licence

The code written for this repository is released under the MIT licence (see `LICENSE`). The datasets keep their original licences (see `data/README.md`).
