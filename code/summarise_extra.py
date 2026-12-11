"""
summarise_extra.py  -  two supporting tables

  Table_B5_optimistic_MStunedT_vs_all.csv  optimistic protocol: MA-GBFRS (run key MS_tunedT) against each
                                           method, mean difference, W/T/L (+-0.5 point tie band), Wilcoxon p
  Table_F5_highnoise_25_30.csv             leakage-free protocol, 25 % and 30 % noise only: MA-GBFRS-PF
                                           (run key Proposed) against the strongest methods

Usage: python summarise_extra.py   (after run_final.py collect and run_optimistic.py collect)
"""
import os

import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
TIE = 0.005

# Optimistic protocol: per dataset and noise level, the grid value with the best mean test accuracy.
op = pd.read_csv(os.path.join(RES, "optim_all_folds.csv"))
op["param"] = op["param"].fillna("")
pm = op.groupby(["dataset", "noise", "method", "param"]).acc.mean().reset_index()
best = pm.loc[pm.groupby(["dataset", "noise", "method"]).acc.idxmax()]
cell = best.pivot_table(index=["dataset", "noise"], columns="method", values="acc")
rows = []
for m in ["HANDI", "FAR_FIE", "ALL", "FRDMAR", "FNRS", "FS_NDEM", "GBFRS", "GBFRS_code", "FRFS"]:
    d = cell["MS_tunedT"] - cell[m]
    rows.append(dict(vs=m, diff=round(d.mean(), 4), W=int((d > TIE).sum()), T=int((d.abs() <= TIE).sum()),
                     L=int((d < -TIE).sum()), p=wilcoxon(cell["MS_tunedT"], cell[m]).pvalue))
b5 = pd.DataFrame(rows)
b5.round(5).to_csv(os.path.join(RES, "Table_B5_optimistic_MStunedT_vs_all.csv"), index=False)
print(b5.to_string(index=False))

# Leakage-free protocol, high noise.
fn = pd.read_csv(os.path.join(RES, "final_all_folds.csv"))
cell = fn.groupby(["dataset", "noise", "method"]).acc.mean().unstack()
hi = cell[cell.index.get_level_values("noise") >= 0.25]
rows = []
for m in ["ALL", "HANDI", "FAR_FIE", "FRDMAR", "MS_tunedT", "GBFRS"]:
    d = hi["Proposed"] - hi[m]
    rows.append(dict(vs=m, cells=len(d), mean_diff=round(d.mean(), 4), wins=int((d > TIE).sum()),
                     ties=int((d.abs() <= TIE).sum()), losses=int((d < -TIE).sum()),
                     p=round(wilcoxon(hi["Proposed"], hi[m]).pvalue, 4)))
f5 = pd.DataFrame(rows)
f5.to_csv(os.path.join(RES, "Table_F5_highnoise_25_30.csv"), index=False)
print(f5.to_string(index=False))
