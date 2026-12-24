"""
gbfrs_summarise.py
Builds the reproduction tables from protoA_all_runs.csv and protoB_all_folds.csv.
Paper values: GBFRS rows of Table II (arXiv 2501.18413), typed in from the PDF.
"""
import os
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DS = ["zoo", "lymphography", "primary-tumor", "balance-scale", "iono", "Diabetes", "wdbc", "audit_risk", "wine"]
NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PAPER_GBFRS = {   # Table II, GBFRS row, columns in DS order (Parkinson_Multiple not obtainable)
    0.00: [.9500, .8356, .7116, .9768, .7953, .7350, .9137, .9908, .9600],
    0.05: [.8500, .8218, .6810, .9370, .8501, .6762, .8767, .9486, .9149],
    0.10: [.8256, .7402, .6738, .8837, .7492, .6462, .7938, .8946, .8635],
    0.15: [.7165, .6697, .6254, .8348, .7047, .6135, .7639, .7845, .7565],
    0.20: [.6857, .6377, .6064, .7690, .6579, .6214, .6703, .7547, .7681],
    0.25: [.5362, .5552, .6026, .7143, .5892, .5613, .6439, .7112, .6663],
    0.30: [.5781, .4793, .5893, .6381, .5677, .5522, .5978, .6465, .5802],
}


def paper_long():
    return pd.DataFrame([dict(dataset=d, noise=r, paper=v) for r, vals in PAPER_GBFRS.items()
                         for d, v in zip(DS, vals)])


def protocol_A(fname="protoA_all_runs.csv"):
    a = pd.read_csv(f"{OUT}/{fname}")
    out = []
    for key in ["code", "text"]:
        # authors' rule: per seed, keep the purity T with the best CV score, then average over seeds
        best = a.loc[a.groupby(["dataset", "noise", "seed", "method"])[key].idxmax()]
        g = best.groupby(["dataset", "noise", "method"]).agg(acc=(key, "mean"), nfeat=("nfeat", "mean")).reset_index()
        g["scoring"] = key
        out.append(g)
    return pd.concat(out)


def protocol_B():
    b = pd.read_csv(f"{OUT}/protoB_all_folds.csv")
    return b.groupby(["dataset", "noise", "method"]).agg(acc=("acc", "mean"), sd=("acc", "std"),
                                                          nfeat=("nfeat", "mean")).reset_index()


if __name__ == "__main__":
    P = paper_long()
    A = protocol_A()
    AS = protocol_A("protoA_shuffled_all_runs.csv") if os.path.exists(f"{OUT}/protoA_shuffled_all_runs.csv") else None
    B = protocol_B()
    # Table R1: GBFRS reproduction vs paper (authors' protocol)
    r1 = P.copy()
    for meth in ["GBFRS_code", "GBFRS_paper"]:
        for sc in ["code", "text"]:
            s = A[(A.method == meth) & (A.scoring == sc)][["dataset", "noise", "acc"]]
            r1 = r1.merge(s.rename(columns={"acc": f"{meth}_A{sc}"}), on=["dataset", "noise"])
            if AS is not None:
                s2 = AS[(AS.method == meth) & (AS.scoring == sc)][["dataset", "noise", "acc"]]
                r1 = r1.merge(s2.rename(columns={"acc": f"{meth}_As{sc}"}), on=["dataset", "noise"])
    r1.to_csv(f"{OUT}/Table_R1_reproduction_vs_paper.csv", index=False)
    # Table R2: all methods under leakage-free protocol B
    r2 = B.pivot_table(index=["dataset", "noise"], columns="method", values="acc").reset_index()
    r2.to_csv(f"{OUT}/Table_R2_protocolB_accuracy.csv", index=False)
    r2n = B.pivot_table(index=["dataset", "noise"], columns="method", values="nfeat").reset_index()
    r2n.to_csv(f"{OUT}/Table_R2b_protocolB_nfeatures.csv", index=False)
    # Table R3: mean over the 9 datasets per noise level, both protocols
    a_mean = A.groupby(["scoring", "noise", "method"]).acc.mean().unstack("method")
    b_mean = B.groupby(["noise", "method"]).acc.mean().unstack("method")
    p_mean = P.groupby("noise").paper.mean()
    with open(f"{OUT}/Table_R3_means.txt", "w") as fh:
        fh.write("Mean accuracy over 9 datasets\n\nPaper Table II, GBFRS:\n" + p_mean.round(4).to_string())
        fh.write("\n\nProtocol A, test labels noisy (as the released code computes):\n"
                 + a_mean.loc["code"].round(4).to_string())
        fh.write("\n\nProtocol A, test labels clean (as the paper text states):\n"
                 + a_mean.loc["text"].round(4).to_string())
        if AS is not None:
            as_mean = AS.groupby(["scoring", "noise", "method"]).acc.mean().unstack("method")
            fh.write("\n\nProtocol A with shuffled folds, test labels noisy:\n" + as_mean.loc["code"].round(4).to_string())
            fh.write("\n\nProtocol A with shuffled folds, test labels clean:\n" + as_mean.loc["text"].round(4).to_string())
        fh.write("\n\nProtocol B, leakage-free nested CV (clean test labels):\n" + b_mean.round(4).to_string())
    print(open(f"{OUT}/Table_R3_means.txt").read())
