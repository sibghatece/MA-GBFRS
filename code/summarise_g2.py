"""
summarise_g2.py
Usage:  python summarise_g2.py dev       candidates vs references on development folds (repeat 0)
        python summarise_g2.py confirm   all methods on the fresh confirmation folds
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
MODE = sys.argv[1]
if MODE == "dev":
    ref = pd.read_csv(f"{RES}/protoB_ablation_folds.csv")
    ref = ref[(ref.rep == 0) & ref.method.isin(["ALL", "GT_Mpaper_Sfirst", "GT_Mratio_Spath", "Gsig_Mratio_Spath"])]
    df = pd.concat([ref, pd.read_csv(f"{RES}/protoB_g2_dev_folds.csv")], ignore_index=True)
else:
    df = pd.read_csv(f"{RES}/protoB_g2_confirm_folds.csv")

order = ["ALL", "GT_Mpaper_Sfirst", "GT_Mratio_Spath", "Gsig_Mratio_Spath",
         "Gest_Mratio_Spath", "Gestbin_Mratio_Spath", "Gsigov_Mratio_Spath"]
cell = df.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")[order]

t1 = cell.groupby("noise").mean().T
t1["mean"] = cell.mean()
t1["low_noise_0-10"] = cell[cell.index.get_level_values("noise") <= 0.10].mean()
t1["high_noise_20-30"] = cell[cell.index.get_level_values("noise") >= 0.20].mean()

rows = []
for m in order[1:]:
    for r in ["ALL", "GT_Mpaper_Sfirst", "GT_Mratio_Spath"]:
        if m == r:
            continue
        d = cell[m] - cell[r]
        p = wilcoxon(cell[m], cell[r]).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(method=m, vs=r, mean_diff=d.mean(), wins=int((d > 0.005).sum()),
                         ties=int((d.abs() <= 0.005).sum()), losses=int((d < -0.005).sum()), p=p))
t2 = pd.DataFrame(rows)
t3 = (df.assign(f=df.nfeat / df.groupby("dataset").nfeat.transform("max"))
        .groupby("method").agg(feat_fraction=("f", "mean"), sec_per_fold=("sec", "mean")).loc[order])
per_ds = cell.groupby("dataset").mean()

tag = f"g2_{MODE}"
t1.round(4).to_csv(f"{RES}/Table_{tag}_mean_acc.csv")
t2.round(4).to_csv(f"{RES}/Table_{tag}_paired.csv", index=False)
t3.round(4).to_csv(f"{RES}/Table_{tag}_size_time.csv")
per_ds.round(4).to_csv(f"{RES}/Table_{tag}_per_dataset.csv")
pd.set_option("display.width", 220)
print(t1.round(4).to_string(), "\n\n", t2.round(4).to_string(index=False), "\n\n", t3.round(3).to_string(),
      "\n\n", per_ds.round(3).to_string())
