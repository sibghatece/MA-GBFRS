"""
run_v2.py  -  both protocols, three classifiers, 14 datasets, in one pass

For every dataset x noise level x fold x method, and for every value of the method's parameter grid:
  * the selector runs on the whole noisy training fold; the selected subset is scored on the clean test
    fold with 5-NN, CART and SVM (optimistic protocol: the summary later keeps, per dataset and noise
    level, the grid value with the best mean test accuracy over the 10 folds);
  * the selector also runs on each of the three inner training folds (stratified 3-fold inside the noisy
    training fold) and the three classifiers are scored on the inner validation folds (leakage-free
    protocol: the summary keeps, per fold, the grid value with the best inner accuracy, and reports the
    test accuracy of the selection made on the whole training fold with that value).
The selection on the whole training fold is the same run in both protocols (same seed), so each method
costs one run per grid value plus three inner runs per grid value; methods without a parameter skip the
inner runs. A selector that returns no feature is given all features.

Folds: repeated stratified 5-fold, 2 repeats, seed 777. Label noise: the GBFRS routine on the training
labels only (gbfrs_lib.add_label_noise), with a seed fixed by the noise level, repeat and fold.
On datasets with more than 100 features every search stops at KMAX = 50 features.

One job = one (dataset, noise, repeat, fold, method); jobs are saved to jobs/v2/<key>.json and skipped
on restart, so methods can be added later without rerunning the others.

Usage:  python run_v2.py [dataset ...]       run missing jobs (all datasets by default)
        python run_v2.py collect             merge into results/v2_folds/<dataset>.csv.gz
Environment: NJOBS (parallel jobs, default 2), METHODS (comma list to restrict), OPT_ONLY (comma list of
methods, or method:dataset pairs, whose inner runs are skipped: optimistic protocol only), TIME_BUDGET_H (hours
after which no new job starts; jobs already running finish), HARD_STOP_H (hours after which running jobs are
stopped and the run ends). A later run picks up every job that has no file yet.
"""
import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import multiprocessing as mp
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import gbfrs_lib as G
import proposed_lib as P
import baselines_lib as BL
import mafrfs_lib as MF
import gbrs_lib as GB
import fnib_lib as FN
import sfw_lib as SW
import wfrs_lib as WF

JOBDIR = os.path.join(ROOT, "jobs", "v2")
NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PURITY = [round(1 - i * 0.05, 2) for i in range(1, 9)]          # 0.95 ... 0.60
SEED, REPS, WIDE, KCAP = 777, 2, 100, 50
OPT_ONLY = set(filter(None, os.environ.get("OPT_ONLY", "").split(",")))   # methods run without inner tuning
DATASETS = G.DATASETS + G.DATASETS_EXTRA

CLASSIFIERS = {"knn": lambda: KNeighborsClassifier(n_neighbors=5),
               "cart": lambda: DecisionTreeClassifier(random_state=0),
               "svm": lambda: SVC()}

# name -> (selector(X, y, param, rng), grid(d))
METHODS = {
    "GBFRS_code": (lambda X, y, T, r: G.gbfrs_code_reduce(X, y, T, r), lambda d: PURITY),
    "GBFRS":      (lambda X, y, T, r: P.VARIANTS["GT_Mpaper_Sfirst"](X, y, T, r), lambda d: PURITY),
    "MA-GBFRS":   (lambda X, y, T, r: P.VARIANTS["GT_Mratio_Spath"](X, y, T, r), lambda d: PURITY),
    "ABL_path":   (lambda X, y, T, r: P.VARIANTS["GT_Mpaper_Spath"](X, y, T, r), lambda d: PURITY),
    "ABL_margin": (lambda X, y, T, r: P.VARIANTS["GT_Mratio_Sfirst"](X, y, T, r), lambda d: PURITY),
    "MA-GBFRS-PF": (lambda X, y, T, r: P.VARIANTS_G2["Gestbin_Mratio_Spath"](X, y, None, r), lambda d: [None]),
    "GEN_purity": (lambda X, y, T, r: P.VARIANTS_G2["Gest_Mratio_Spath"](X, y, None, r), lambda d: [None]),
    "GEN_gtest":  (lambda X, y, T, r: P.VARIANTS_G2["Gsigov_Mratio_Spath"](X, y, None, r), lambda d: [None]),
    "MAFRFS":     (lambda X, y, p, r: MF.mafrfs_reduce(X, y, **p), lambda d: MF.GRID),
    "GBRS":       (lambda X, y, p, r: GB.gbrs_reduce(X, y, **p), GB.grid),
    "FNIB":       (lambda X, y, p, r: FN.fnib_reduce(X, y, **p), lambda d: FN.GRID),
    "SFW":        (lambda X, y, p, r: SW.sfw_reduce(X, y, **p), lambda d: SW.GRID),
    "WFRS":       (lambda X, y, p, r: WF.wfrs_reduce(X, y, **p), lambda d: WF.GRID),
}
for _name, (_fn, _grid) in BL.BASELINES.items():
    METHODS[_name] = ((lambda f: (lambda X, y, p, r: f(X, y, **p)))(_fn), (lambda g: (lambda d: g))(_grid))


def _set_cap(d):
    cap = KCAP if d > WIDE else None
    for mod in (G, P, BL, MF, GB, FN, SW, WF):
        mod.KMAX = cap


def _scores(Xa, ya, Xb, yb, sel):
    return {c: float(np.mean(make().fit(Xa[:, sel], ya).predict(Xb[:, sel]) == yb)) for c, make in CLASSIFIERS.items()}


def run_job(name, rate, rep, fold, tr, te, mname):
    warnings.filterwarnings("ignore")
    out = job_path((name, rate, rep, fold, None, None, mname))
    if os.path.exists(out):
        return
    X, y = G.load_dataset(name)
    d = X.shape[1]
    _set_cap(d)
    sc = G.minmax_fit(X[tr])
    Xtr, Xte = sc(X[tr]), sc(X[te])
    ytr = G.add_label_noise(y[tr], rate, np.random.RandomState(7919 * rep + 31 * fold + int(rate * 100) + SEED))
    yte = y[te]
    seed = 100 * rep + fold
    inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(Xtr, ytr))
    rows = []
    if mname == "ALL":
        sel = list(range(d))
        inn = [_scores(Xtr[a], ytr[a], Xtr[b], ytr[b], sel) for a, b in inner]
        row = dict(method="ALL", param="", nfeat=d, sel="", sec=0.0, sec_inner=0.0)
        row.update({f"test_{c}": v for c, v in _scores(Xtr, ytr, Xte, yte, sel).items()})
        row.update({f"inner_{c}": float(np.mean([s[c] for s in inn])) for c in CLASSIFIERS})
        rows.append(row)
    else:
        fn, gridf = METHODS[mname]
        grid = gridf(d)
        for p in grid:
            t0 = time.time()
            sel = fn(Xtr, ytr, p, np.random.RandomState(seed)) or list(range(d))
            sec = time.time() - t0
            row = dict(method=mname, param=json.dumps(p), nfeat=len(sel), sel=" ".join(map(str, sel)), sec=sec)
            row.update({f"test_{c}": v for c, v in _scores(Xtr, ytr, Xte, yte, sel).items()})
            t0 = time.time()
            if len(grid) > 1 and mname not in OPT_ONLY and f"{mname}:{name}" not in OPT_ONLY:
                inn = []
                for a, b in inner:
                    s = fn(Xtr[a], ytr[a], p, np.random.RandomState(seed)) or list(range(d))
                    inn.append(_scores(Xtr[a], ytr[a], Xtr[b], ytr[b], s))
                row.update({f"inner_{c}": float(np.mean([s[c] for s in inn])) for c in CLASSIFIERS})
            else:
                row.update({f"inner_{c}": np.nan for c in CLASSIFIERS})
            row["sec_inner"] = time.time() - t0
            rows.append(row)
    for r in rows:
        r.update(dataset=name, noise=rate, rep=rep, fold=fold)
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rows, fh)
    os.replace(tmp, out)


# The run's start is passed to the job processes, which import this file afresh.
T_START = float(os.environ.get("RUN_T_START") or time.time())
BUDGET = float(os.environ.get("TIME_BUDGET_H", "0") or 0) * 3600      # no new job starts after this (0 = no limit)
HARD_STOP = float(os.environ.get("HARD_STOP_H", "0") or 0) * 3600     # running jobs are stopped and the run ends (0 = no limit)


def all_jobs(datasets, methods):
    jobs = []
    for dname in datasets:
        X, y = G.load_dataset(dname)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPS, random_state=SEED)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            rep, fold = divmod(k, 5)
            for r in NOISE:
                for m in methods:
                    jobs.append((dname, r, rep, fold, tr, te, m))
    return jobs


def job_path(job):
    name, rate, rep, fold, _, _, mname = job
    return os.path.join(JOBDIR, f"{name}__n{int(round(rate * 100)):02d}__r{rep}__f{fold}__{mname}.json")


def _job_process(job):
    try:
        run_job(*job)
    except Exception as e:                       # one failing job must not stop the others
        print("ERROR", job[0], job[1], job[6], f"{type(e).__name__}: {str(e)[:200]}", flush=True)
        sys.exit(1)


def run_all(jobs, njobs):
    """Each job runs in its own process, started from a clean fork server; at most njobs at a time.
    No queue or lock is shared between jobs, so a job that dies or hangs holds up only its own slot."""
    from multiprocessing.connection import wait
    ctx = mp.get_context("forkserver")
    os.environ["RUN_T_START"] = repr(T_START)
    todo = [j for j in jobs if not os.path.exists(job_path(j))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    running, t0, ended = {}, time.time(), False      # running: sentinel -> (process, job, start)
    while todo or running:
        now = time.time() - T_START
        if not ended and ((BUDGET and now > BUDGET) or (HARD_STOP and now > HARD_STOP)):
            if todo:
                print(f"time budget reached: {len(todo)} jobs not started", flush=True)
            todo, ended = [], True
        while todo and len(running) < njobs:
            job = todo.pop(0)
            p = ctx.Process(target=_job_process, args=(job,), daemon=True)
            p.start()
            running[p.sentinel] = (p, job, time.time())
        if not running:
            break
        for s in wait(list(running), timeout=30):
            p, job, st = running.pop(s)
            p.join()
            done = p.exitcode == 0 and os.path.exists(job_path(job))
            status = round(time.time() - st, 1) if done else f"ERROR exit code {p.exitcode}"
            print(job[0], job[1], job[6], status, f"t={time.time() - t0:.0f}s", flush=True)
        if HARD_STOP and time.time() - T_START > HARD_STOP and running:
            for p, job, st in running.values():
                p.kill()
            for p, job, st in running.values():
                p.join()
                print(job[0], job[1], job[6], "hard stop: stopped, to be rerun", f"t={time.time() - t0:.0f}s", flush=True)
            running = {}
    n_done = sum(os.path.exists(job_path(j)) for j in jobs)
    print(f"{len(jobs)} jobs checked, {n_done} done, {time.time() - t0:.0f} s this session", flush=True)


if __name__ == "__main__":
    os.makedirs(JOBDIR, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "collect":
        rows = []
        for f in sorted(os.listdir(JOBDIR)):
            if f.endswith(".json"):
                rows.extend(json.load(open(os.path.join(JOBDIR, f))))
        os.makedirs(os.path.join(RES, "v2_folds"), exist_ok=True)
        for d, part in pd.DataFrame(rows).groupby("dataset"):
            part.to_csv(os.path.join(RES, "v2_folds", d + ".csv.gz"), index=False)
        print(f"collected {len(rows)} rows")
        sys.exit(0)
    dsets = sys.argv[1:] or DATASETS
    meths = os.environ.get("METHODS", "").split(",") if os.environ.get("METHODS") else ["ALL"] + list(METHODS)
    jobs = all_jobs(dsets, meths)
    # longest jobs first so that the workers finish together
    order = {m: i for i, m in enumerate(["FNIB", "GBRS", "MAFRFS", "WFRS", "SFW", "FAR_FIE", "FNRS", "HANDI", "FS_NDEM"])}
    jobs.sort(key=lambda j: order.get(j[6], 99))
    run_all(jobs, int(os.environ.get("NJOBS", "2")))
