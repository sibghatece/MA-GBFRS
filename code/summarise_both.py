"""
summarise_both.py  -  optimistic and leakage-free protocols side by side
Inputs: optim_all_folds.csv (run_optimistic.py), final_all_folds.csv (run_final.py)
Outputs:
  Table_B1_both_protocols.csv     per method: mean accuracy, mean rank, Proposed-minus-method, W/T/L and
                                  Wilcoxon p over the 63 dataset x noise cells, for each protocol
  Table_B2_optimistic_by_noise.csv mean accuracy over the 9 datasets per noise level (optimistic protocol)
  Table_B3_optimistic_acc_<noise>.csv per-dataset mean +- sd over 10 folds, best grid value (optimistic)
  Table_B4_optimistic_best_params.csv grid value picked per dataset x noise (optimistic)
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, friedmanchisquare

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
ORDER = ["ALL", "FRFS", "FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS_code", "GBFRS",
         "MS_tunedT", "Gest", "Gsigov", "Proposed"]
DS = ["zoo", "lymphography", "primary-tumor", "balance-scale", "iono", "Diabetes", "wdbc", "audit_risk", "wine"]

# ---------------- optimistic: best grid value per dataset x noise by mean test accuracy
op = pd.read_csv(os.path.join(RES, "optim_all_folds.csv"))
op["param"] = op["param"].fillna("")
pm = op.groupby(["dataset", "noise", "method", "param"]).acc.mean().reset_index()
best = pm.loc[pm.groupby(["dataset", "noise", "method"]).acc.idxmax()]
best[["dataset", "noise", "method", "param", "acc"]].round(4).to_csv(
    os.path.join(RES, "Table_B4_optimistic_best_params.csv"), index=False)
opt_rows = op.merge(best[["dataset", "noise", "method", "param"]], on=["dataset", "noise", "method", "param"])
cell_o = opt_rows.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")[ORDER]

# ---------------- leakage-free
fn = pd.read_csv(os.path.join(RES, "final_all_folds.csv"))
cell_h = fn.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")[ORDER]


def stats(cell, tag):
    ranks = cell.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
    out = []
    for m in ORDER:
        d = cell["Proposed"] - cell[m]
        p = wilcoxon(cell["Proposed"], cell[m]).pvalue if m != "Proposed" and np.any(d != 0) else np.nan
        out.append({"method": m, f"{tag}_mean_acc": cell[m].mean(), f"{tag}_mean_rank": ranks[m].mean(),
                    f"{tag}_prop_minus": d.mean(),
                    f"{tag}_W/T/L": f"{int((d > 0.005).sum())}/{int((d.abs() <= 0.005).sum())}/{int((d < -0.005).sum())}",
                    f"{tag}_wilcoxon_p": p})
    chi, pf = friedmanchisquare(*[cell[m].values for m in ORDER])
    return pd.DataFrame(out), chi, pf


so, chi_o, pf_o = stats(cell_o, "optimistic")
sh, chi_h, pf_h = stats(cell_h, "leakfree")
b1 = so.merge(sh, on="method")
b1.round(4).to_csv(os.path.join(RES, "Table_B1_both_protocols.csv"), index=False)

b2 = cell_o.groupby("noise").mean().T
b2["mean"] = cell_o.mean()
b2.round(4).to_csv(os.path.join(RES, "Table_B2_optimistic_by_noise.csv"))

g = opt_rows.groupby(["noise", "dataset", "method"]).acc
mean, sd = g.mean().unstack("method")[ORDER], g.std().unstack("method")[ORDER]
for nz in sorted(op.noise.unique()):
    t = (mean.loc[nz].reindex(DS).round(4).astype(str) + " ± " + sd.loc[nz].reindex(DS).round(4).astype(str)).T
    t.to_csv(os.path.join(RES, f"Table_B3_optimistic_acc_noise{int(round(nz * 100)):02d}.csv"))

with open(os.path.join(RES, "Table_B1_friedman.txt"), "w") as fh:
    fh.write(f"Optimistic protocol: Friedman chi2 = {chi_o:.3f}, p = {pf_o:.3g}\n"
             f"Leakage-free protocol: Friedman chi2 = {chi_h:.3f}, p = {pf_h:.3g}\n")
pd.set_option("display.width", 260)
print(b1.round(4).to_string(index=False))
print(open(os.path.join(RES, "Table_B1_friedman.txt")).read())
print(b2.round(4).to_string())
