"""
check_propositions.py  -  numerical checks of Propositions 1 to 4 (Section S-I of the supplement)

  1  bounds of the margin dependency: 100 random feature subsets for each of 56 sets of balls
  2  one sample per ball: the margin dependency equals the classical rough set dependency
  3  adding one random feature can lower the dependency
  4  the first-stop subset is the start of the full-path subset, in every stored run
and an independent implementation of Eqs. (11)-(14) and (17)-(19), compared with proposed_lib.py.

The 56 sets of balls: first training fold of every dataset, 0 and 20 percent label noise, T = 0.95 and 0.75,
with the seeds of the experiments. Usage:  python check_propositions.py    (about one hour on two cores)
Writes results/v2/proposition_checks.txt.
"""
import collections
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
import analyze_v2 as AN
import gbfrs_lib as G
import proposed_lib as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = G.DATASETS + G.DATASETS_EXTRA


def fold_data(name, rate):
    """First of the ten training folds, scaled, with the label noise of run_v2.py."""
    X, y = G.load_dataset(name)
    tr, _ = next(iter(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(X, y)))
    Xtr = G.minmax_fit(X[tr])(X[tr])
    return Xtr, G.add_label_noise(y[tr], rate, np.random.RandomState(int(rate * 100) + 777))


def ball_stats(y, balls):
    top = [collections.Counter(y[b].tolist()).most_common(1)[0] for b in balls]
    return np.array([t[0] for t in top]), np.array([t[1] / len(b) for t, b in zip(top, balls)]), \
        np.array([len(b) for b in balls], float)


def gamma(X, y, balls, B, st):
    """Eqs. (11)-(14), written directly from the text; returns the dependency, distances, radii, label mask."""
    L, p, N = st
    Xb = X[:, B]
    C = np.array([Xb[b].mean(0) for b in balls])
    r = np.array([np.linalg.norm(Xb[b] - C[j], axis=1).mean() for j, b in enumerate(balls)])
    d = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    q = d / (d + r[:, None] + r[None, :] + 1e-12)
    other = L[:, None] != L[None, :]
    Q = np.where(other, q, np.inf).min(1)
    Q[~np.isfinite(Q)] = 0.0
    return float(np.sum(N * p * Q) / len(y)), d, r, other


def full_path(X, y, balls, st, K):
    """Eqs. (17)-(19)."""
    sel, rest, path = [], list(range(X.shape[1])), []
    while rest and len(sel) < K:
        v = [gamma(X, y, balls, sel + [a], st)[0] for a in rest]
        j = int(np.argmax(v)); sel.append(rest.pop(j)); path.append(v[j])
    return sel[:int(np.argmax(path)) + 1]


def pawlak(X, y, B):
    labs = collections.defaultdict(set)
    keys = [tuple(r) for r in X[:, B]]
    for k, l in zip(keys, y):
        labs[k].add(l)
    return float(np.mean([len(labs[k]) == 1 for k in keys]))


def gamma_singletons(X, y, B):
    Xb = X[:, B]
    d2 = ((Xb[:, None, :] - Xb[None, :, :]) ** 2).sum(2)
    Q = np.where(y[:, None] != y[None, :], (d2 > 0).astype(float), np.inf).min(1)
    Q[~np.isfinite(Q)] = 0.0
    return float(Q.mean())


def check_dataset(name):
    n = collections.Counter()
    for rate in (0.0, 0.2):
        X, y = fold_data(name, rate)
        d = X.shape[1]
        K = 50 if d > 100 else d
        P.KMAX = K
        rs2 = np.random.RandomState(2)
        for _ in range(40):                                        # Proposition 2
            B = sorted(rs2.choice(d, size=rs2.randint(1, min(d, 6) + 1), replace=False).tolist())
            n["crisp"] += 1; n["crisp_diff"] += gamma_singletons(X, y, B) != pawlak(X, y, B)
        for T in (0.95, 0.75):
            balls = G.generate_balls(X, y, T, np.random.RandomState(0))
            st = ball_stats(y, balls)
            pbar = float(np.sum(st[2] * st[1]) / len(y))
            lib = P.VARIANTS["GT_Mratio_Spath"](X, y, T, np.random.RandomState(0))
            n["sets"] += 1; n["same_subset"] += full_path(X, y, balls, st, K) == list(lib)
            rs = np.random.RandomState(3)
            for _ in range(100):                                   # Propositions 1 and 3
                k = rs.randint(1, d)
                B = sorted(rs.choice(d, size=k, replace=False).tolist())
                g, D, r, other = gamma(X, y, balls, B, st)
                n["subsets"] += 1; n["above_pbar"] += g > pbar + 1e-12
                if np.all(((D >= r[:, None] + r[None, :]) & (D > 1e-9)) | ~other) and len(set(st[0].tolist())) > 1:
                    n["separated"] += 1; n["below_half"] += g < pbar / 2 - 1e-9
                rest = [a for a in range(d) if a not in B]
                a = rest[rs.randint(len(rest))]
                n["dropped"] += gamma(X, y, balls, B + [a], st)[0] < g - 1e-9
    print("  ", name, "done", flush=True)
    return n


def main():
    out = []
    say = lambda s: (print(s, flush=True), out.append(s))
    n = sum(Parallel(n_jobs=-1)(delayed(check_dataset)(d) for d in reversed(DS)), collections.Counter())
    say(f"independent implementation selects the same subset as proposed_lib.py: {n['same_subset']} of {n['sets']} sets of balls")
    say(f"Proposition 1: {n['subsets']} random subsets, dependency above the mean purity in {n['above_pbar']}; "
        f"{n['separated']} subsets meet the separation condition, dependency below half the mean purity in {n['below_half']}")
    say(f"Proposition 2: {n['crisp']} random subsets, different from the classical dependency in {n['crisp_diff']}")
    say(f"Proposition 3: adding one random feature lowers the dependency in {n['dropped']} of {n['subsets']} cases "
        f"({100 * n['dropped'] / n['subsets']:.1f} percent)")
    df = AN.read_folds(usecols=["method", "param", "sel", "dataset", "noise", "rep", "fold"])
    key = ["dataset", "noise", "rep", "fold", "param"]
    S = {m: df[df.method == m].set_index(key).sel.sort_index() for m in ("GBFRS", "ABL_path", "ABL_margin", "MA-GBFRS")}
    for first, path, lab in (("ABL_margin", "MA-GBFRS", "margin"), ("GBFRS", "ABL_path", "GBFRS distance")):
        a, b = S[first].str.split(), S[path].reindex(S[first].index).str.split()
        ok = sum(y_[:len(x)] == x for x, y_ in zip(a, b)); more = sum(len(y_) > len(x) for x, y_ in zip(a, b))
        say(f"Proposition 4 ({lab}): first-stop subset starts the full-path subset in {ok} of {len(a)} runs; "
            f"the full path keeps extra features in {more} ({100 * more / len(a):.1f} percent)")
    os.makedirs(os.path.join(ROOT, "results", "v2"), exist_ok=True)
    open(os.path.join(ROOT, "results", "v2", "proposition_checks.txt"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
