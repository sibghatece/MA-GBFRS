"""
summarise_final.py  -  final tables from final_all_folds.csv
Table_F1_mean_by_noise.csv     mean accuracy over the 9 datasets at each noise level, every method
Table_F2_acc_<noise>.csv       per-dataset accuracy, mean +- sd over the 10 test folds (one file per noise level)
Table_F3_ranks_tests.csv       mean Friedman rank over the 63 dataset x noise cells; Wilcoxon signed-rank
                               test of the proposed method against each method (wins / ties / losses at 0.005)
Table_F4_size_time.csv         mean subset size (absolute and fraction of features) and selection time per fold
Friedman chi-square and p-value are printed and written to Table_F3_friedman.txt.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
ORDER = ["ALL", "FRFS", "FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS_code", "GBFRS",
         "MS_tunedT", "Gest", "Gsigov", "Proposed"]
DS = ["zoo", "lymphography", "primary-tumor", "balance-scale", "iono", "Diabetes", "wdbc", "audit_risk", "wine"]

df = pd.read_csv(os.path.join(RES, "final_all_folds.csv"))
cell = df.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")[ORDER]

# F1
f1 = cell.groupby("noise").mean().T
f1["mean"] = cell.mean()
f1.round(4).to_csv(os.path.join(RES, "Table_F1_mean_by_noise.csv"))

# F2
g = df.groupby(["noise", "dataset", "method"]).acc
mean, sd = g.mean().unstack("method")[ORDER], g.std().unstack("method")[ORDER]
for nz in sorted(df.noise.unique()):
    t = (mean.loc[nz].reindex(DS).round(4).astype(str) + " ± " + sd.loc[nz].reindex(DS).round(4).astype(str)).T
    t.to_csv(os.path.join(RES, f"Table_F2_acc_noise{int(round(nz * 100)):02d}.csv"))

# F3
ranks = cell.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)   # 1 = best
stat, pf = friedmanchisquare(*[cell[m].values for m in ORDER])
rows = []
for m in ORDER:
    d = cell["Proposed"] - cell[m]
    p = wilcoxon(cell["Proposed"], cell[m]).pvalue if m != "Proposed" and np.any(d != 0) else np.nan
    rows.append(dict(method=m, mean_acc=cell[m].mean(), mean_rank=ranks[m].mean(),
                     proposed_minus_method=d.mean(), proposed_wins=int((d > 0.005).sum()),
                     ties=int((d.abs() <= 0.005).sum()), proposed_losses=int((d < -0.005).sum()),
                     wilcoxon_p=p))
f3 = pd.DataFrame(rows)
f3.round(4).to_csv(os.path.join(RES, "Table_F3_ranks_tests.csv"), index=False)
with open(os.path.join(RES, "Table_F3_friedman.txt"), "w") as fh:
    fh.write(f"Friedman test over {len(cell)} dataset x noise cells, {len(ORDER)} methods: "
             f"chi2 = {stat:.3f}, p = {pf:.3g}\n")

# F4
nmax = df.groupby("dataset").nfeat.transform("max")
f4 = df.assign(frac=df.nfeat / nmax).groupby("method").agg(nfeat=("nfeat", "mean"), feat_fraction=("frac", "mean"),
                                                           sec_per_fold=("sec", "mean")).loc[ORDER]
f4.round(4).to_csv(os.path.join(RES, "Table_F4_size_time.csv"))

pd.set_option("display.width", 250)
print(f1.round(4).to_string(), "\n")
print(f3.round(4).to_string(index=False), "\n")
print(open(os.path.join(RES, "Table_F3_friedman.txt")).read())
print(f4.round(3).to_string())
