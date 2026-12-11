"""
summarise_ablation.py
Reads protoB_ablation_folds.csv and writes Table_A1..A3.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
df = pd.read_csv(f"{RES}/protoB_ablation_folds.csv")
cell = df.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")   # 63 cells
order = ["ALL", "GT_Mpaper_Sfirst", "GT_Mpaper_Spath", "GT_Mratio_Sfirst", "GT_Mratio_Spath",
         "Gsig_Mpaper_Sfirst", "Gsig_Mpaper_Spath", "Gsig_Mratio_Sfirst", "Gsig_Mratio_Spath"]
cell = cell[order]

# A1: mean accuracy over 9 datasets per noise level
a1 = cell.groupby("noise").mean().T
a1["mean_all_noise"] = cell.mean()
a1.round(4).to_csv(f"{RES}/Table_A1_ablation_mean_acc.csv")

# A2: paired comparison over the 63 cells
rows = []
for m in order[1:]:
    for ref in ["ALL", "GT_Mpaper_Sfirst"]:
        if m == ref:
            continue
        d = cell[m] - cell[ref]
        p = wilcoxon(cell[m], cell[ref]).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(method=m, vs=ref, mean_diff=d.mean(), wins=int((d > 0.005).sum()),
                         ties=int((d.abs() <= 0.005).sum()), losses=int((d < -0.005).sum()), wilcoxon_p=p))
a2 = pd.DataFrame(rows)
a2.round(4).to_csv(f"{RES}/Table_A2_ablation_paired.csv", index=False)

# A3: subset size and selection time
a3 = df.groupby("method").agg(nfeat=("nfeat", "mean"), sec_per_fold=("sec", "mean")).loc[order]
a3["feat_fraction"] = (df.assign(f=df.nfeat / df.groupby("dataset").nfeat.transform("max"))
                         .groupby("method").f.mean().loc[order])
a3.round(4).to_csv(f"{RES}/Table_A3_ablation_size_time.csv")

# per-dataset view of the full proposal vs GBFRS and ALL
pdv = cell[["ALL", "GT_Mpaper_Sfirst", "Gsig_Mratio_Spath"]].round(3)
pdv.to_csv(f"{RES}/Table_A4_per_dataset.csv")

pd.set_option("display.width", 200)
print("A1 mean accuracy (9 datasets)\n", a1.round(4).to_string())
print("\nA2 paired over 63 cells\n", a2.round(4).to_string(index=False))
print("\nA3 size and time\n", a3.round(3).to_string())
