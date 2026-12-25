# MA-GBFRS: Margin-Aware Granular-Ball Fuzzy Rough Sets for Feature Selection Under Label Noise

This repository holds the code, data and fold-level results for MA-GBFRS and its parameter-free variant MA-GBFRS-PF.
Both are feature selectors built on granular-ball fuzzy rough sets (GBFRS, Lian et al.). MA-GBFRS makes two changes to GBFRS:

- **Radius-purity margin:** a pair of balls is scored by d_st / (d_st + r_s + r_t), and each ball is weighted by its purity, so wide or impure balls count less.
- **Full-path search:** the greedy forward search runs over the full path and keeps the prefix with the highest dependency, instead of stopping at the first step that brings no gain.

MA-GBFRS-PF also removes the purity threshold T. It sets T to one minus the leave-one-out 5-NN label disagreement of the training data (at least 0.5), and splits a ball only when a one-sided binomial test finds its purity significantly below that value.

## What is compared

- 14 UCI datasets with label noise of 0, 5, 10, 15, 20, 25 and 30 % in the training labels. The method was designed on the first nine. Sonar, Libras, Musk1, Arrhythmia and Hill-Valley were added after the design was fixed.
- 16 methods: all features, FRFS, FAR_FIE, FS_NDEM, FRDMAR, FNRS, HANDI, GBFRS (as printed and as released), MAFRFS, GBRS, FNIB, WFRS, SFW, MA-GBFRS and MA-GBFRS-PF.
- Three classifiers: 5-NN, CART and SVM (RBF kernel).
- Two protocols. **Leakage-free (LF):** the parameter is tuned by inner 3-fold cross-validation on the noisy training fold, and the accuracy is measured on the clean test fold. **Optimistic (Opt):** the parameter is the grid value with the best mean test accuracy, the rule used in the GBFRS and HANDI papers.
- The dataset is the unit of every main test (Friedman, Nemenyi, Holm-corrected Wilcoxon). The same tests over all dataset-noise cells are given for reference only, because cells of one dataset share samples and folds.

## Main results (5-NN, mean over 14 datasets)

| Method | LF accuracy (%) | LF rank | Opt accuracy (%) | Opt rank |
|---|---|---|---|---|
| MA-GBFRS | 73.27 | 3.86 | 74.35 | 3.86 |
| MA-GBFRS-PF | 73.01 | 5.64 | 73.01 | 9.93 |
| GBFRS | 70.19 | 8.96 | 72.21 | 9.14 |
| HANDI | 72.63 | 6.68 | 73.97 | 5.64 |
| MAFRFS | 72.89 | 5.79 | 74.53 | 4.07 |
| WFRS | 69.39 | 8.75 | 70.57 | 9.21 |
| All features | 73.64 | 4.86 | 73.64 | 9.21 |

- MA-GBFRS is above GBFRS by 3.07 points (LF, p = 0.009) and 2.14 points (Opt, p = 0.003).
- Under the leakage-free protocol MA-GBFRS does not exceed all features (-0.37 points, p = 1.000). It keeps 53 % of the features.
- The differences from HANDI, FAR_FIE, MAFRFS, FNIB, WFRS and SFW are not significant.
- With equal 5-NN distances broken at random instead of by row order, MA-GBFRS keeps the best mean rank and its gain over GBFRS is 2.34 points (LF, p = 0.017) and 1.84 points (Opt, p = 0.002).
- With CART and SVM the gain over GBFRS is 0.57 to 1.27 points and is not significant.

All tables are in `assets/` (CSV and Word) and all tests are in `results/v2/`.

## Installation

Python 3.10 or later; the results were produced with Python 3.13.

```
pip install -r requirements.txt
```

`pandoc` is needed only to put Section S-I (the proofs) into the supplementary Word file.

## How to check the results

All scripts are in `code/` and are run from that folder.

| Step | Command | Time |
|---|---|---|
| Recompute every mean, rank and test from the fold-level results | `python analyze_v2.py` | about 10 s |
| Rebuild all figures, tables and the supplementary file | `python make_assets_v2.py` | about 1 min |
| Rerun one split with all methods and compare it with the stored rows | `python check_rerun.py` | about 2 min |
| Same for a chosen dataset, noise level, fold and methods | `python check_rerun.py wine 0.1 0 GBFRS MA-GBFRS` | under 1 min |
| Score 5-NN again with equal distances broken at random (Tables S24 and S25) | `python check_ties.py` | about 2 min |
| Time all selectors on one processor core (Table IV, Fig. S4) | `python time_selectors.py` | 30 to 60 min |
| Check Propositions 1 to 4 on the data | `python check_propositions.py` | about 1 h |

About one percent of the granular-ball runs can select a different subset on another computer, because k-means and the greedy search break floating-point ties.

**Full rerun of the experiments** (19,600 jobs, about 330 hours on one processor core). Finished jobs are kept in `jobs/` and skipped on restart.

```
cd code
NJOBS=4 python run_v2.py              # all datasets, or name them: python run_v2.py wine sonar
python run_v2.py collect
python analyze_v2.py
python make_assets_v2.py
```

GBRS rebuilds its balls for every candidate subset, so its leakage-free results cover the first nine datasets only. Set `OPT_ONLY=GBRS:sonar,GBRS:libras,GBRS:musk1,GBRS:arrhythmia,GBRS:hillvalley606` to run it in the same way.

**Earlier steps on the first nine datasets**

```
python gbfrs_experiments.py A                 # GBFRS reproduction, authors' protocol (Table S1)
SHUFFLE=1 python gbfrs_experiments.py A       # same with shuffled folds
python gbfrs_experiments.py B                 # GBFRS reproduction, leakage-free protocol
python gbfrs_summarise.py
python run_proposed.py                        # design stage: margin and search, folds with seed 2026
python run_g2.py dev                          # design stage: three ball generators, folds with seed 2026
python summarise_ablation.py
python summarise_g2.py dev
```

The binomial test was chosen from `run_g2.py dev`; the choice is recorded in `results/g2_primary_choice.txt`. `run_g2.py confirm` repeats the comparison on the folds of the main experiments (seed 777). These are new splits of the same nine datasets, not independent data; the five added datasets serve that purpose.

## Method names and run keys

| Name | Run key in `results/v2_folds/` | Code |
|---|---|---|
| MA-GBFRS | `MA-GBFRS` | `proposed_lib.VARIANTS["GT_Mratio_Spath"]` |
| MA-GBFRS-PF | `MA-GBFRS-PF` | `proposed_lib.VARIANTS_G2["Gestbin_Mratio_Spath"]` |
| Full path only | `ABL_path` | `proposed_lib.VARIANTS["GT_Mpaper_Spath"]` |
| Margin only | `ABL_margin` | `proposed_lib.VARIANTS["GT_Mratio_Sfirst"]` |
| Purity split, G test (other ball generators) | `GEN_purity`, `GEN_gtest` | `proposed_lib.VARIANTS_G2` |
| GBFRS as printed in the paper | `GBFRS` | `proposed_lib.VARIANTS["GT_Mpaper_Sfirst"]` |
| GBFRS, released code | `GBFRS_code` | `gbfrs_lib.gbfrs_code_reduce` |
| FNRS, HANDI, FAR_FIE, FS_NDEM, FRDMAR, FRFS | same names | `baselines_lib.py` |
| MAFRFS, GBRS, FNIB, WFRS, SFW | same names | `mafrfs_lib.py`, `gbrs_lib.py`, `fnib_lib.py`, `wfrs_lib.py`, `sfw_lib.py` |
| All features | `ALL` | classifier on all features |

Each row of `results/v2_folds/<dataset>.csv.gz` is one selector run: method, parameter value, selected features (column indices in the order of selection), test accuracy of the three classifiers, inner cross-validation accuracy, and run time.
The jobs were run on more than one machine, and the grid values of MAFRFS, FNIB, WFRS and SFW share one stored search, so these run times are not comparable between methods. Use `results/v2/selector_times.csv` for that.

## Repository layout

```
code/      methods, experiment, summary and figure scripts, and the text of Section S-I
data/      datasets and the accuracies printed in Table II of the GBFRS paper
results/   v2_folds/ (fold-level results), v2/ (summary tables and tests), and the files of the earlier steps
assets/    figures (TIFF, SVG, PNG), tables (CSV, Word) and Supplementary_Material.docx
```

## Version notes

- **1.2.1:** `estimate_eta()` leaves the sample itself out of its own vote also when other samples have the same feature values. This raises the estimate on Primary-tumor only, where the threshold stays at its lower limit of 0.5, so no selected subset, accuracy or test changes. Fig. 5 now uses all ten training folds. `check_ties.py` and Tables S24 and S25 are new.
- **1.2.0:** WFRS added as the sixteenth method.

## Acknowledgements

GBFRS is the work of X. Lian, S. Xia, B. Sang, G. Wang and X. Gao ("GBFRS: Robust Fuzzy Rough Sets via Granular Ball Computing", doi:10.1109/TNNLS.2026.3681370). Their code is at https://github.com/lianxiaoyu724/GBFRS. The label-noise routine, the purity-threshold ball generation and `gbfrs_code_reduce()` in `gbfrs_lib.py` follow that released code so that GBFRS is compared as its authors ran it; these parts remain the work of the GBFRS authors. The interpretation choices made for each compared method are listed in the header of its file.

## Citation

If you use this code, please cite the accompanying paper. Citation details: [to be added]. The archived code and results have the DOI 10.5281/zenodo.25096023.

## Licence

The code written for this repository is released under the MIT licence (see `LICENSE`). The datasets keep their original licences (see `data/README.md`).
