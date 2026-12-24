"""
analyze_v2.py  -  summary tables and tests for the fold-level results in results/v2_folds/ (written by run_v2.py collect)

For each classifier (knn, cart, svm) and each protocol:
  Opt  per dataset x noise x method, the grid value with the best mean test accuracy over the 10 folds;
  LF   per fold, the grid value with the best inner (3-fold) accuracy; its test accuracy is reported.
Cells (dataset x noise) in which no training label was flipped in any fold are dropped from the tests
(they repeat the 0 % cell). Tests, against MA-GBFRS:
  dataset level   Friedman, Nemenyi critical difference, Wilcoxon signed-rank with Holm correction
  cell level      the same over all kept cells (reported for comparison only: cells share a dataset)
  W/T/L           wins / ties / losses with a 0.5-point tie band
Means are rounded to 9 decimals before ranking and testing, so two methods with the same accuracy share a rank
instead of being ordered by floating-point rounding. Wilcoxon drops zero differences and uses the exact
distribution for up to 50 untied differences.
Ablation, each step against the previous one (Holm over the step set): GBFRS -> ABL_path -> MA-GBFRS,
GBFRS -> ABL_margin -> MA-GBFRS, MA-GBFRS vs All features; dataset and cell level.
GBRS is run with the optimistic protocol only on the datasets in GBRS_OPT_ONLY (nested tuning is too slow
there); any inner scores it has on them are ignored. So the leakage-free tests are reported twice:
  LF        every method except GBRS, on every dataset
  LF+GBRS   every method, on the datasets where GBRS has leakage-free results

Usage: python analyze_v2.py [datasets ...]   (default: every dataset in results/v2_folds/)
Writes results/v2/*.csv and results/v2/summary.txt.
"""
import glob
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, friedmanchisquare, studentized_range
from sklearn.model_selection import RepeatedStratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gbfrs_lib as G

RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "v2")
CLFS = ["knn", "cart", "svm"]
CTRL = "MA-GBFRS"
MAIN = ["ALL", "FRFS", "FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS_code", "GBFRS",
        "MAFRFS", "GBRS", "FNIB", "WFRS", "SFW", "MA-GBFRS", "MA-GBFRS-PF"]
NAMES = {"ALL": "All features", "GBFRS_code": "GBFRS (code)"}
STEPS = [("ABL_path", "GBFRS", "full path vs GBFRS"),
         ("ABL_margin", "GBFRS", "margin vs GBFRS"),
         ("MA-GBFRS", "ABL_path", "margin added to full path"),
         ("MA-GBFRS", "ABL_margin", "full path added to margin"),
         ("MA-GBFRS", "ALL", "MA-GBFRS vs all features")]
TIE = 0.5
SEED, REPS = 777, 2
# methods whose grid values share one stored search per fold: the parameter that only cuts the stored path, and
# the value for which the search was run; the other values cost no time and are left out by time_selectors.py
SHARED = {"MAFRFS": ("frac", 0.3), "FNIB": ("frac", 0.1), "SFW": ("frac", 0.1), "WFRS": ("delta", 0.001)}
GBRS_OPT_ONLY = ["sonar", "libras", "musk1", "arrhythmia", "hillvalley606"]


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def signed_rank_p(a, b):
    """Two-sided Wilcoxon signed-rank p-value; zero differences dropped, exact when possible."""
    d = np.round(np.asarray(a, float) - np.asarray(b, float), 9)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    exact = len(d) <= 50 and len(np.unique(np.abs(d))) == len(d)
    return float(wilcoxon(d, method="exact" if exact else "approx").pvalue)


def nemenyi_cd(J, N, alpha=0.05):
    q = studentized_range.ppf(1 - alpha, J, 1e7) / np.sqrt(2)
    return q, q * np.sqrt(J * (J + 1) / (6.0 * N))


def zero_flip_cells(datasets, noise):
    rows = []
    for d in datasets:
        X, y = G.load_dataset(d)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPS, random_state=SEED)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            rep, fold = divmod(k, 5)
            for r in noise:
                yn = G.add_label_noise(y[tr], r, np.random.RandomState(7919 * rep + 31 * fold + int(r * 100) + SEED))
                rows.append(dict(dataset=d, noise=r, flipped=int((yn != y[tr]).sum()), n_train=len(tr)))
    f = pd.DataFrame(rows)
    g = f.groupby(["dataset", "noise"]).agg(flipped_mean=("flipped", "mean"), n_train=("n_train", "mean"),
                                            folds_zero=("flipped", lambda s: int((s == 0).sum()))).reset_index()
    g["actual_rate_pct"] = 100 * g.flipped_mean / g.n_train
    return g, set(map(tuple, g[(g.noise > 0) & (g.folds_zero == len(f) // len(g))][["dataset", "noise"]].values))


def select(df, clf):
    """Per-fold test accuracy (percent) of the chosen grid value, for both protocols."""
    t, inn = f"test_{clf}", f"inner_{clf}"
    df = df.copy()
    df.loc[(df.method == "GBRS") & df.dataset.isin(GBRS_OPT_ONLY), inn] = np.nan
    df["param"] = df["param"].fillna("")
    df["gi"] = df.groupby(["dataset", "noise", "rep", "fold", "method"]).cumcount()       # grid order
    key = ["dataset", "noise", "method"]
    pm = df.groupby(key + ["param"])[t].mean().reset_index()
    pm["gi"] = df.groupby(key + ["param"]).gi.first().values
    pm = pm.sort_values(key + [t, "gi"], ascending=[True] * 3 + [False, True])
    best = pm.drop_duplicates(key)[key + ["param"]]
    opt = df.merge(best, on=key + ["param"])
    single = df.groupby(key).param.transform("nunique") == 1
    lf = df[single | df[inn].notna()].copy()
    lf["_s"] = lf[inn].fillna(-1.0)
    lf = lf.sort_values(["dataset", "noise", "rep", "fold", "method", "_s", "gi"],
                        ascending=[True] * 5 + [False, True]).drop_duplicates(["dataset", "noise", "rep", "fold", "method"])
    out = {}
    for tag, z in (("Opt", opt), ("LF", lf)):
        z = z.assign(acc=100 * z[t])
        out[tag] = z[["dataset", "noise", "rep", "fold", "method", "param", "nfeat", "sec", "acc"]]
    # methods whose grid has more than one value but no inner scores have no leakage-free result
    multi = df.groupby("method").param.nunique() > 1
    no_inner = [m for m in multi[multi].index if df.loc[df.method == m, inn].isna().all()]
    out["LF"] = out["LF"][~out["LF"].method.isin(no_inner)]
    return out, no_inner


def compare(C, methods, ctrl=CTRL):
    methods = [m for m in methods if m in C.columns]
    C = C[methods].dropna().round(9)
    N, J = len(C), len(methods)
    rk = C.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
    chi, pf = friedmanchisquare(*[C[m].values for m in methods])
    q, cd = nemenyi_cd(J, N)
    rows = []
    for m in methods:
        r = dict(method=NAMES.get(m, m), mean_acc=C[m].mean(), mean_rank=rk[m].mean())
        if m != ctrl:
            d = C[ctrl] - C[m]
            r.update({"W/T/L": f"{(d > TIE).sum()}/{(d.abs() <= TIE).sum()}/{(d < -TIE).sum()}",
                      "diff": d.mean(), "p": signed_rank_p(C[ctrl], C[m])})
        rows.append(r)
    t = pd.DataFrame(rows)
    mask = t.method != NAMES.get(ctrl, ctrl)
    t.loc[mask, "p_holm"] = holm(t.loc[mask, "p"])
    return t.sort_values("mean_rank").reset_index(drop=True), dict(N=N, J=J, chi2=chi, p=pf, q=q, CD=cd)


def steps(C):
    rows = []
    ok = [(a, b, lab) for a, b, lab in STEPS if a in C and b in C]
    for lvl, Z in (("datasets", C.groupby(level="dataset").mean()), ("cells", C)):
        Z = Z.round(9)
        ps = [signed_rank_p(Z[a], Z[b]) for a, b, _ in ok]
        for (a, b, lab), p, ph in zip(ok, ps, holm(ps)):
            d = Z[a] - Z[b]
            rows.append(dict(level=lvl, N=len(Z), test=lab, A=a, B=b, mean_A=Z[a].mean(), mean_B=Z[b].mean(),
                             diff=d.mean(), **{"W/T/L": f"{(d > TIE).sum()}/{(d.abs() <= TIE).sum()}/{(d < -TIE).sum()}"},
                             p=p, p_holm=ph))
    return pd.DataFrame(rows)


def timed_runs(df):
    """The rows whose time is that of a full selector run (see SHARED)."""
    ok = np.ones(len(df), bool)
    for m, (key, first) in SHARED.items():
        i = np.flatnonzero((df.method == m).values)
        ok[i] = [json.loads(s)[key] == first for s in df.param.values[i]]
    return df[ok]


def read_folds(usecols=None):
    """Every job of run_v2.py: one gzipped CSV file per dataset in results/v2_folds/."""
    files = sorted(glob.glob(os.path.join(RES, "v2_folds", "*.csv.gz")))
    return pd.concat([pd.read_csv(f, usecols=usecols, dtype={"param": str, "sel": str}) for f in files], ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = read_folds()
    if len(sys.argv) > 1:
        df = df[df.dataset.isin(sys.argv[1:])]
    datasets = sorted(df.dataset.unique())
    flips, dup = zero_flip_cells(datasets, sorted(df.noise.unique()))
    flips.round(3).to_csv(os.path.join(OUT, "noise_flips_per_cell.csv"), index=False)
    lines = [f"datasets: {len(datasets)}; cells dropped (no flipped label in any fold): {sorted(dup)}"]
    tables, ablation, means = [], [], []
    for clf in CLFS:
        sel, no_inner = select(df, clf)
        if no_inner:
            lines.append(f"[{clf}] no leakage-free result (grid without inner scores): {no_inner}")
        for tag, z in sel.items():
            C = z.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")
            C = C[~C.index.isin(list(dup))]
            means.append(C.assign(protocol=tag, classifier=clf).reset_index())
            runs = [(tag, MAIN)] if tag == "Opt" else [("LF", [m for m in MAIN if m != "GBRS"]), ("LF+GBRS", MAIN)]
            for ptag, meths in runs:
                for lvl, Z in (("datasets", C.groupby(level="dataset").mean()), ("cells", C)):
                    t, s = compare(Z, meths)
                    t.insert(0, "level", lvl); t.insert(0, "protocol", ptag); t.insert(0, "classifier", clf)
                    tables.append(t)
                    lines.append(f"[{clf} {ptag} {lvl}] N={s['N']} J={s['J']} Friedman chi2={s['chi2']:.1f} "
                                 f"p={s['p']:.2e} q={s['q']:.3f} CD={s['CD']:.2f}")
            a = steps(C)
            a.insert(0, "protocol", tag); a.insert(0, "classifier", clf)
            ablation.append(a)
    pd.concat(tables).round(4).to_csv(os.path.join(OUT, "main_tests.csv"), index=False)
    pd.concat(ablation).round(4).to_csv(os.path.join(OUT, "ablation_steps.csv"), index=False)
    pd.concat(means).round(3).to_csv(os.path.join(OUT, "cell_means.csv"), index=False)
    size = df.groupby(["method", "dataset"]).nfeat.mean().reset_index()
    size.round(3).to_csv(os.path.join(OUT, "subset_size.csv"), index=False)
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
