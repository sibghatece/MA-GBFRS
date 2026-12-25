"""
check_ties.py  -  how much do the 5-NN results depend on the order of the training rows?

Several datasets hold binary or integer features. On a small subset of such features many training samples are
equally far from a test sample, and scikit-learn then takes the five neighbors by row order. This script scores
every stored subset again with such ties broken at random (mean of 50 draws for each test sample) and repeats the
5-NN means, ranks and tests of analyze_v2.py. The subsets are the stored ones, and the parameter values of the
leakage-free protocol are the stored choices; the optimistic protocol picks its values from the new scores.

Input : ../results/v2_folds/<dataset>.csv.gz
Output: ../results/v2/tie_check.csv        accuracy, rank, W/T/L and Holm-corrected p for both rules and protocols
        ../results/v2/tie_check_steps.csv      the five ablation steps of Table V(b), Holm-corrected
        ../results/v2/tie_check_datasets.csv   accuracy per dataset

Usage:  python check_ties.py        (about 2 minutes on two processor cores)
"""
import glob
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import analyze_v2 as AN

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METHODS = ["ALL", "FRFS", "FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS_code", "GBFRS", "MAFRFS", "GBRS",
           "FNIB", "WFRS", "SFW", "MA-GBFRS", "MA-GBFRS-PF"]
EXTRA = ["ABL_path", "ABL_margin"]
ADDED = ["sonar", "libras", "musk1", "arrhythmia", "hillvalley606"]     # GBRS has no leakage-free results here
CELL = ["dataset", "noise", "method"]
STEPS = [("ABL_path", "GBFRS"), ("ABL_margin", "GBFRS"), ("MA-GBFRS", "ABL_path"), ("MA-GBFRS", "ABL_margin"),
         ("MA-GBFRS", "ALL")]
DRAWS, K = 50, 5


def tie_accuracy(D, ytr, yte, labels, rng):
    """Expected 5-NN accuracy when equal distances are broken at random. D: test x train squared distances."""
    D = D.round(12)
    d5 = np.partition(D, K - 1, axis=1)[:, K - 1][:, None]
    less, eq = D < d5, D == d5
    onehot = (ytr[:, None] == labels).astype(np.int64)
    votes = less.astype(np.int64) @ onehot
    need = K - less.sum(1)
    sure = eq.sum(1) == need
    right = np.zeros(len(yte))
    v = votes[sure] + eq[sure].astype(np.int64) @ onehot
    right[sure] = labels[v.argmax(1)] == yte[sure]                   # equal votes: lowest label, as in scikit-learn
    for i in np.flatnonzero(~sure):
        cand = np.flatnonzero(eq[i])
        pick = np.argsort(rng.random((DRAWS, len(cand))), axis=1)[:, :need[i]]
        v = votes[i] + onehot[cand[pick]].sum(1)
        right[i] = np.mean(labels[v.argmax(1)] == yte[i])
    return right.mean(), 1 - sure.mean()


def score_dataset(path):
    sys.path.insert(0, HERE)
    import gbfrs_lib as G
    from scipy.spatial.distance import cdist
    from sklearn.model_selection import RepeatedStratifiedKFold
    import warnings
    warnings.filterwarnings("ignore", message="The least populated class")
    g = pd.read_csv(path, dtype={"param": str, "sel": str})
    g = g[g.method.isin(METHODS + EXTRA)].copy()
    g["param"], g["sel"] = g.param.fillna(""), g.sel.fillna("")
    d = g.dataset.iloc[0]
    X, y = G.load_dataset(d)
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(X, y))
    labels, key, out = np.unique(y), ["rep", "fold", "noise", "sel"], []
    for (rep, fold, r), h in g.drop_duplicates(key).groupby(key[:3]):
        tr, te = folds[rep * 5 + fold]
        scale = G.minmax_fit(X[tr])
        A, B = scale(X[tr]), scale(X[te])
        ytr = G.add_label_noise(y[tr], r, np.random.RandomState(7919 * rep + 31 * fold + int(r * 100) + 777))
        rng = np.random.default_rng(777)
        for sel in h.sel:
            S = [int(a) for a in sel.split()] or list(range(X.shape[1]))
            out.append((rep, fold, r, sel) + tie_accuracy(cdist(B[:, S], A[:, S], "sqeuclidean"), ytr, y[te], labels, rng))
    return g.merge(pd.DataFrame(out, columns=key + ["tie_knn", "tied"]), on=key)


def dataset_means(df, col, protocol):
    if protocol == "Opt":
        a = df.groupby(CELL + ["param"])[col].mean().groupby(CELL).max()
    else:
        q = df[~((df.method == "GBRS") & df.dataset.isin(ADDED))].copy()
        q["f"] = q.inner_knn.fillna(-1)
        a = q.sort_values("f", ascending=False, kind="stable").drop_duplicates(CELL + ["rep", "fold"]).groupby(CELL)[col].mean()
    a = a.unstack("method") * 100
    a = a[~a.index.isin([("zoo", .05), ("libras", .05)])]             # no label is changed in these two cells
    return a.groupby(level="dataset").mean().round(9)


def tests(diff):
    """Signed-rank p-values of the per-dataset differences and their Holm correction, as in analyze_v2.py."""
    p = {k: AN.signed_rank_p(v, 0 * v) for k, v in diff.items()}
    return p, dict(zip(p, AN.holm(list(p.values()))))


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(ROOT, "results", "v2_folds", "*.csv.gz")))
    df = pd.concat(Parallel(n_jobs=2)(delayed(score_dataset)(f) for f in files), ignore_index=True)
    rows, per, steps = [], [], []
    for protocol in ("LF", "Opt"):
        main_m = [m for m in METHODS if protocol == "Opt" or m != "GBRS"]
        for rule, col in (("row order", "test_knn"), ("random", "tie_knn")):
            Z = dataset_means(df, col, protocol)
            rank = Z[main_m].rank(axis=1, ascending=False).mean()
            diff = {m: Z["MA-GBFRS"] - Z[m] for m in main_m if m != "MA-GBFRS"}
            p, ph = tests(diff)
            for m in main_m:
                v = diff.get(m)
                rows.append(dict(protocol=protocol, ties=rule, method=m, mean_acc=Z[m].mean(), mean_rank=rank.get(m),
                                 gain_of_MA_GBFRS=None if v is None else v.mean(), median_gain=None if v is None else v.median(),
                                 WTL=None if v is None else f"{(v > .5).sum()}/{(v.abs() <= .5).sum()}/{(v < -.5).sum()}",
                                 p=p.get(m), p_holm=ph.get(m)))
            sd = {s: Z[s[0]] - Z[s[1]] for s in STEPS}
            sp, sh = tests(sd)
            steps += [dict(protocol=protocol, ties=rule, variant=s[0], without=s[1], gain=sd[s].mean(),
                           median_gain=sd[s].median(), p=sp[s], p_holm=sh[s]) for s in STEPS]
            per.append(Z[main_m + EXTRA].assign(protocol=protocol, ties=rule).reset_index())
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "v2", "tie_check.csv"), index=False, float_format="%.4f")
    pd.concat(per).to_csv(os.path.join(ROOT, "results", "v2", "tie_check_datasets.csv"), index=False, float_format="%.4f")
    steps = pd.DataFrame(steps)
    steps.to_csv(os.path.join(ROOT, "results", "v2", "tie_check_steps.csv"), index=False, float_format="%.4f")
    print(out.round(3).to_string())
    print(steps.round(4).to_string())
    print("share of test samples with a tie at the fifth neighbor, by dataset (all runs):")
    print((df.groupby("dataset").tied.mean() * 100).round(1).to_dict())
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
