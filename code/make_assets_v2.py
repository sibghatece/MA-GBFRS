"""
make_assets_v2.py  -  figures, tables and supplementary material of the paper
                      (14 datasets, 16 methods, 5-NN, CART and SVM, optimistic and leakage-free protocols)

Reads (no feature selector is re-run):
  ../results/v2_folds/*.csv.gz                     every job of run_v2.py (written by run_v2.py collect)
  ../results/Table_R1_reproduction_vs_paper.csv    reproduction of GBFRS under the authors' protocol
  ../results/v2/selector_times.csv                 run times (written by time_selectors.py)
  ../results/v2/tie_check*.csv                     5-NN results with ties broken at random (written by check_ties.py)
  ../data/gbfrs_published_table2.csv               accuracies printed in Table II of the GBFRS paper
The parameter choice of both protocols, the dropped zero-flip cells and every statistical test come from
analyze_v2.py (select, zero_flip_cells, compare, steps), so every number here matches results/v2/*.csv.
Three light checks use gbfrs_lib.py and proposed_lib.py: the impurity estimate on training folds, the
dependency along the greedy path, and toy balls for two schematics.

Output (ASSETS_OUT, default ../assets):
  Fig01-Fig05, FigS1-FigS6   1200-dpi greyscale TIFF, SVG in svg/, 300-dpi PNG in preview/
  Tables_main.docx           Tables I-VI (best value per column in bold)
  Supplementary_Material.docx  Section S-I (from supplement_proofs.md, needs pandoc), Figs. S1-S6, Tables S1-S25
  Table_*.csv, captions.txt, data/ (checks and run information)
Usage:  python make_assets_v2.py
"""
import io
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import analyze_v2 as AN
import gbfrs_lib as G

OUT = os.environ.get("ASSETS_OUT", os.path.join(ROOT, "assets"))
DPI = 1200
NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
DS9 = ["zoo", "lymphography", "primary-tumor", "balance-scale", "iono", "Diabetes", "wdbc", "audit_risk", "wine"]
DS_NEW = ["sonar", "libras", "musk1", "arrhythmia", "hillvalley606"]
DS = DS9 + DS_NEW
DS_LABEL = {"zoo": "Zoo", "lymphography": "Lymphography", "primary-tumor": "Primary-tumor",
            "balance-scale": "Balance-scale", "iono": "Ionosphere", "Diabetes": "Diabetes", "wdbc": "WDBC",
            "audit_risk": "Audit-risk", "wine": "Wine", "sonar": "Sonar", "libras": "Libras", "musk1": "Musk1",
            "arrhythmia": "Arrhythmia", "hillvalley606": "Hill-Valley"}
NAME = {"ALL": "All features", "GBFRS_code": "GBFRS (code)"}
nm = lambda k: NAME.get(k, k)
MAIN = AN.MAIN                                                  # the 16 compared methods (run keys)
MAIN_LF = [m for m in MAIN if m != "GBRS"]                      # GBRS: optimistic only on the 5 wide sets
ORDER = [nm(m) for m in MAIN]
CLFS = AN.CLFS
CLF_LABEL = {"knn": "5-NN", "cart": "CART", "svm": "SVM"}
REF = {"FAR_FIE": "Hu et al., 2006", "FRFS": "Jensen and Shen, 2009", "FS_NDEM": "Hu et al., 2010",
       "FRDMAR": "Chen and Zhao, 2010", "FNRS": "Wang et al., 2016", "HANDI": "Wang et al., 2018",
       "GBFRS": "Lian et al., 2026", "GBFRS (code)": "Lian et al., 2026 (released code)",
       "MAFRFS": "Xu et al., 2026", "GBRS": "Xia et al., 2025", "FNIB": "Yang et al., 2022",
       "WFRS": "Wang et al., 2025", "SFW": "Yang et al., 2025"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlelocation": "left", "xtick.direction": "out", "ytick.direction": "out",
    "mathtext.fontset": "stix", "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

_DIMS = {}


def dims(d):
    if d not in _DIMS:
        _DIMS[d] = G.load_dataset(d)[0].shape
    return _DIMS[d]


def selector_times():
    """Mean time of one selector run on the first nine datasets, all measured on one processor core (time_selectors.py)."""
    t = pd.read_csv(os.path.join(RES, "v2", "selector_times.csv"))
    assert set(t.dataset) == set(DS9) and set(t.method) == set(MAIN) - {"ALL"}
    return t.groupby("method").sec.mean().rename(index=nm)


# ============================================================================ data and tests
def load():
    df = AN.read_folds()
    assert set(df.dataset) == set(DS), sorted(set(df.dataset) ^ set(DS))
    n_jobs = df[["dataset", "noise", "rep", "fold", "method"]].drop_duplicates().shape[0]
    assert n_jobs == 14 * 20 * 70, n_jobs
    sel = {c: AN.select(df, c)[0] for c in CLFS}                # per-fold rows chosen by each protocol
    flips, dup = AN.zero_flip_cells(DS, NOISE)
    return df, sel, dup, flips


def cells(sel, clf, tag, drop=()):
    """Dataset x noise x method mean accuracy (%) over the 10 folds."""
    C = sel[clf][tag].groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")
    return C[~C.index.isin(list(drop))] if drop else C


def tests(sel, dup, clf, tag, level="datasets", methods=None, datasets=None):
    """The analysis of analyze_v2.main: zero-flip cells dropped, then dataset means (or cells)."""
    C = cells(sel, clf, tag, dup)
    if datasets is not None:
        C = C[C.index.get_level_values("dataset").isin(datasets)]
    Z = C.groupby(level="dataset").mean() if level == "datasets" else C
    if methods is None:
        methods = MAIN if tag == "Opt" else MAIN_LF
    t, s = AN.compare(Z, methods)
    return t.set_index("method"), s, Z


# ============================================================================ light checks
def check_eta():
    """Impurity estimate (leave-one-out 5-NN disagreement) on the ten training folds."""
    import proposed_lib as P
    from sklearn.model_selection import RepeatedStratifiedKFold
    rows = []
    for d in DS:
        X, y = G.load_dataset(d)
        for k, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(X, y)):
            rep, fold = divmod(k, 5)
            Xtr = G.minmax_fit(X[tr])(X[tr])
            for r in NOISE:
                ytr = G.add_label_noise(y[tr], r, np.random.RandomState(7919 * rep + 31 * fold + int(r * 100) + 777))
                rows.append(dict(dataset=d, noise=r, rep=rep, fold=fold, eta_hat=P.estimate_eta(Xtr, ytr),
                                 actual=float(np.mean(ytr != y[tr]))))
    return pd.DataFrame(rows)


def dependency_path(X, y, balls, kmax):
    """Value of (14) after each step of the greedy path, written as proposed_lib._select computes it."""
    from collections import Counter
    m, d = len(balls), X.shape[1]
    owner = np.empty(len(y), int)
    for j, b in enumerate(balls):
        owner[b] = j
    C = np.array([X[b].mean(0) for b in balls])
    L = np.array([Counter(y[b].tolist()).most_common(1)[0][0] for b in balls])
    Pp = np.array([Counter(y[b].tolist()).most_common(1)[0][1] / len(b) for b in balls])
    W = np.array([len(b) for b in balls], float) / len(y)
    nb = np.bincount(owner, minlength=m).astype(float)
    diff2 = (X - C[owner]) ** 2
    other = L[:, None] != L[None, :]

    def dep(D2, S2):
        D = np.sqrt(D2)
        R = np.bincount(owner, weights=np.sqrt(S2), minlength=m) / nb
        Q = D / (D + R[:, None] + R[None, :] + 1e-12)
        F = np.where(other, Q, np.inf); mn = F.min(1); mn[~np.isfinite(mn)] = 0
        return float(np.sum(W * Pp * mn))

    rest, path, sel = list(range(d)), [], []
    D2 = np.zeros((m, m)); S2 = np.zeros(len(y))
    while rest and (kmax is None or len(sel) < kmax):
        vals = [dep(D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2, S2 + diff2[:, a]) for a in rest]
        j = int(np.argmax(vals)); a = rest[j]
        D2 = D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2; S2 = S2 + diff2[:, a]
        rest.remove(a); sel.append(a); path.append(vals[j])
    return np.array(path), sel


def check_paths(sel):
    """Path of every dataset at 20 % noise, repeat 0, fold 0, with the T that the leakage-free 5-NN
    protocol chose for MA-GBFRS on that fold; checks the end of the path against the stored subset
    (nfeat_job) and against the library's own selection rerun on this machine (matches_rerun).
    The two can differ where k-means meets exact distance ties (categorical records): the
    machine that ran the job may then break the ties differently and build other balls."""
    from sklearn.model_selection import RepeatedStratifiedKFold
    import proposed_lib as P
    lf = sel["knn"]["LF"]
    out = {}
    for d in DS:
        X, y = G.load_dataset(d)
        tr, te = next(iter(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(X, y)))
        Xtr = G.minmax_fit(X[tr])(X[tr])
        ytr = G.add_label_noise(y[tr], 0.20, np.random.RandomState(0 + 0 + 20 + 777))
        row = lf.query("method=='MA-GBFRS' and dataset==@d and noise==0.2 and rep==0 and fold==0").iloc[0]
        T = float(json.loads(row.param))
        kmax = 50 if X.shape[1] > 100 else None
        balls = G.generate_balls(Xtr, ytr, T, np.random.RandomState(0))
        p, order = dependency_path(Xtr, ytr, balls, kmax)
        first = next((i for i in range(1, len(p)) if p[i] <= p[i - 1]), len(p))
        best = int(np.argmax(p)) + 1
        P.KMAX = kmax
        rerun = P.VARIANTS["GT_Mratio_Spath"](Xtr, ytr, T, np.random.RandomState(0))
        P.KMAX = None
        out[d] = dict(path=p, first=first, best=best, T=T, nfeat_job=int(row.nfeat),
                      matches_job=bool(best == int(row.nfeat)), matches_rerun=bool(list(rerun) == order[:best]))
    return out


# ============================================================================ figure helpers
def save_tiff(fig, name):
    os.makedirs(os.path.join(OUT, "svg"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    Image.open(buf).convert("L").save(os.path.join(OUT, name + ".tiff"), dpi=(DPI, DPI), compression="tiff_lzw")
    fig.savefig(os.path.join(OUT, "svg", name + ".svg"), format="svg")
    fig.savefig(os.path.join(OUT, "preview", name + ".png"), dpi=300)
    plt.close(fig)


STYLE = {
    "MA-GBFRS": dict(color="0.0", ls="-", marker="o", lw=1.6, ms=4, mfc="0.0"),
    "MA-GBFRS-PF": dict(color="0.0", ls="--", marker="s", lw=1.2, ms=3.5, mfc="white"),
    "GBFRS": dict(color="0.45", ls="-", marker="^", lw=1.0, ms=3.5, mfc="0.45"),
    "MAFRFS": dict(color="0.45", ls="--", marker="D", lw=1.0, ms=3, mfc="white"),
    "FAR_FIE": dict(color="0.45", ls=":", marker="v", lw=1.0, ms=3.5, mfc="0.45"),
    "All features": dict(color="0.7", ls="-", marker="x", lw=1.0, ms=3.5, mfc="0.7"),
}


def box(ax, x, y, w, h, text, fs=7.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc="white", ec="black", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="black",
                                 shrinkA=0, shrinkB=0))


# ============================================================================ main-text figures
def fig01():
    # Methods: Fig01_methodology
    # 1. Block diagram of the study; no data are plotted.
    fig, ax = plt.subplots(figsize=(4.35, 5.5))
    ax.set_xlim(0, 1); ax.axis("off")
    W, GAP, PAD = 0.94, 0.036, 0.008
    steps = [(0.045, "Fourteen UCI datasets"),
             (0.062, "Stratified 5-fold split (2 repeats), min-max scaling\nfitted on the training fold"),
             (0.062, "Label noise injected into training labels only\n(0, 5, 10, 15, 20, 25 and 30 %)"),
             (0.122, "Granular-ball generation\nMA-GBFRS: purity threshold $T$\n"
                     "MA-GBFRS-PF: $\\hat{T}$ from leave-one-out 5-NN\ndisagreement, binomial-test and overlap splitting"),
             (0.062, "Radius-purity margin $q_{st}=d_{st}/(d_{st}+r_s+r_t)$,\ndependency weighted by ball purity $p_t$"),
             (0.062, "Greedy forward search over the full path of $K$ steps;\nkeep the prefix with maximum dependency"),
             (0.045, "Selected feature subset"),
             (0.045, "5-NN, CART and SVM classifiers on the clean test fold")]
    y = 0.995; cents = []
    for h, t in steps:
        yc = y - h / 2; box(ax, 0.5, yc, W, h, t); cents.append((yc, h)); y -= h + GAP
    for (y1, h1), (y2, h2) in zip(cents[:-1], cents[1:]):
        arrow(ax, (0.5, y1 - h1 / 2 - PAD), (0.5, y2 + h2 / 2 + PAD))
    y_last = cents[-1][0] - cents[-1][1] / 2 - PAD
    hp = 0.086; yp = y_last - 0.036 - hp / 2
    for xc, t in ((0.255, "Leakage-free protocol:\nparameter tuned by inner\n3-fold CV on training fold"),
                  (0.745, "Optimistic protocol:\nparameter with the best\nmean test accuracy")):
        box(ax, xc, yp, 0.45, hp, t)
        arrow(ax, (0.5, y_last), (xc, yp + hp / 2 + PAD))
    hf = 0.062; yf = yp - hp / 2 - GAP - hf / 2
    box(ax, 0.5, yf, W, hf, "Mean accuracy and rank over datasets, W/T/L, Friedman,\n"
                            "Nemenyi and Holm-corrected Wilcoxon tests")
    for xc in (0.255, 0.745):
        arrow(ax, (xc, yp - hp / 2 - PAD), (xc, yf + hf / 2 + PAD))
    ax.set_ylim(yf - hf / 2 - 0.01, 1.005)
    save_tiff(fig, "Fig01_methodology")


def fig02():
    # Methods: Fig02_margin
    # 1. Schematic of two balls of different classes; no data are plotted.
    # 2. The center distance d is the same in (a) and (b); only the radii change.
    # 3. The printed values are computed from the drawn geometry with p = 1.
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    d = 1.0
    for ax, (ri, rj), lab in zip(axs, ((0.18, 0.15), (0.42, 0.38)), ("(a) Compact balls", "(b) Wide balls")):
        ci, cj = np.array([0.0, 0.0]), np.array([d, 0.0])
        ax.add_patch(Circle(ci, ri, fill=False, lw=1.0, ec="0.0"))
        ax.add_patch(Circle(cj, rj, fill=False, lw=1.0, ec="0.45", ls="--"))
        ax.plot(*ci, "o", ms=3, color="0.0"); ax.plot(*cj, "^", ms=3.5, color="0.45")
        ax.annotate("", xy=cj, xytext=ci, arrowprops=dict(arrowstyle="<->", lw=0.7))
        ax.text(d / 2, 0.04, "$d_{st}$", ha="center", va="bottom", fontsize=8)
        ax.plot([0, 0], [0, -ri], color="0.0", lw=0.7); ax.text(0.03, -ri / 2, "$r_s$", fontsize=8, va="center")
        ax.plot([d, d], [0, rj], color="0.45", lw=0.7); ax.text(d + 0.03, rj / 2, "$r_t$", fontsize=8, va="center")
        ax.text(0, ri + 0.05, "$GB_s$", ha="center", fontsize=8); ax.text(d, -rj - 0.12, "$GB_t$", ha="center", fontsize=8)
        m = d / (d + ri + rj)
        ax.text(1.55, 0.18, f"GBFRS: $d_{{st}}$ = {d:.2f}", fontsize=8, va="center")
        ax.text(1.55, -0.12, f"Margin: $\\dfrac{{d_{{st}}}}{{d_{{st}}+r_s+r_t}}$ = {m:.2f}", fontsize=8, va="center")
        ax.set_xlim(-0.5, 2.65); ax.set_ylim(-0.6, 0.6); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(lab)
    fig.tight_layout(w_pad=0.5)
    save_tiff(fig, "Fig02_margin")


def fig_noise(sel):
    # Methods: Fig04_accuracy_vs_noise
    # 1. 5-NN test accuracy, mean over the 14 datasets at each noise level; each dataset value is the
    #    mean of 10 test folds.
    # 2. (a) leakage-free protocol: grid value chosen by inner 3-fold CV in each training fold;
    #    (b) optimistic protocol: grid value with the best mean test accuracy per dataset and noise level.
    # 3. Six of the 16 methods are drawn; all are in Tables S2 and S5-S18.
    show = ["MA-GBFRS", "MA-GBFRS-PF", "GBFRS", "MAFRFS", "FAR_FIE", "All features"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45), sharey=True)
    out = {}
    for ax, tag, ttl in zip(axs, ("LF", "Opt"), ("(a) Leakage-free protocol", "(b) Optimistic protocol")):
        C = cells(sel, "knn", tag).rename(columns=nm)
        m = C.groupby("noise").mean()
        out[tag] = m[show]
        for meth in show:
            ax.plot(np.array(NOISE) * 100, m[meth].values, label=meth, **STYLE[meth])
        ax.set_title(ttl); ax.set_xlabel("Label noise (%)"); ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
        ax.margins(x=0.04)
    axs[0].set_ylabel("Mean 5-NN accuracy (%)")
    axs[1].tick_params(labelleft=True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(w_pad=1.2)
    save_tiff(fig, "Fig04_accuracy_vs_noise")
    return out


def cd_panel(ax, ranks, n, title):
    k = len(ranks)
    q, cd = AN.nemenyi_cd(k, n)
    r = ranks.sort_values()
    lo, hi = 1, int(np.ceil(r.max()))
    ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, 1.16); ax.axis("off")
    ax.hlines(0.86, lo, hi, color="black", lw=0.8)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0.86, 0.90, color="black", lw=0.8)
        if t % 2 == 1:
            ax.text(t, 0.915, str(t), ha="center", va="bottom", fontsize=6.5)
    ax.hlines(1.09, lo, lo + cd, color="black", lw=1.2)
    ax.vlines([lo, lo + cd], 1.07, 1.11, color="black", lw=1.2)
    ax.text(lo + cd + 0.2, 1.09, f"CD = {cd:.2f}", ha="left", va="center", fontsize=6.5)
    names, vals = list(r.index), r.values
    half = int(np.ceil(k / 2))
    for i, (nmx, v) in enumerate(zip(names, vals)):
        left = i < half
        yy = 0.70 - 0.095 * (i if left else (k - 1 - i))
        xt = lo - 0.25 if left else hi + 0.25
        ax.plot([v, v, xt], [0.86, yy, yy], color="black", lw=0.5)
        ax.text(xt + (-0.15 if left else 0.15), yy, f"{nmx} ({v:.2f})", ha="right" if left else "left",
                va="center", fontsize=6.5, fontweight="bold" if nmx == "MA-GBFRS" else "normal")
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        ax.hlines(0.83 - 0.028 * g, vals[i] - 0.06, vals[j] + 0.06, color="black", lw=1.6)
    ax.text(-0.62, 1.09, title, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)
    return q, cd


def fig_cd(t_opt, t_lf, n):
    # Methods: Fig03_critical_difference
    # 1. 5-NN accuracy averaged over the noise levels of each dataset (zero-flip cells dropped), then
    #    ranked over the methods within each of the 14 datasets (1 = highest) and averaged.
    # 2. Critical difference from the Nemenyi test at alpha = 0.05; thick bars join methods whose mean
    #    ranks differ by less than it.
    # 3. (a) leakage-free protocol, 15 methods (GBRS has no leakage-free result on the five wide
    #    datasets); (b) optimistic protocol, 16 methods.
    fig = plt.figure(figsize=(3.5, 3.5))
    axs = [fig.add_axes([0.29, 0.52, 0.42, 0.46]), fig.add_axes([0.29, 0.01, 0.42, 0.46])]
    b = cd_panel(axs[0], t_lf.mean_rank, n, "(a) Leakage-free")
    a = cd_panel(axs[1], t_opt.mean_rank, n, "(b) Optimistic")
    save_tiff(fig, "Fig03_critical_difference")
    return dict(opt=a, lf=b)


def fig05(eta):
    # Methods: Fig05_noise_estimate
    # 1. Impurity estimate = leave-one-out 5-NN label disagreement on each noisy training fold
    #    (10 folds, 14 datasets).
    # 2. Thin grey lines: each dataset (mean of 10 folds); black line: mean of the 14 datasets.
    # 3. x axis: actual share of changed training labels (mean of 10 folds); dashed line: estimate = actual.
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    g = eta.groupby(["dataset", "noise"]).eta_hat.mean().unstack("noise")
    a = eta.groupby(["dataset", "noise"]).actual.mean().unstack("noise")
    for d in DS:
        ax.plot(a.loc[d].values * 100, g.loc[d].values * 100, color="0.65", lw=0.7)
    ax.plot(a.mean().values * 100, g.mean().values * 100, color="black", lw=1.6, marker="o", ms=3.5,
            label="Mean of 14 datasets")
    ax.plot([0, 30], [0, 30], color="black", ls="--", lw=0.8, label="Estimate = actual rate")
    ax.plot([], [], color="0.65", lw=0.7, label="Individual datasets")
    ax.set_xlabel("Actual label noise (%)"); ax.set_ylabel(r"Estimated impurity $\hat{\eta}$ (%)")
    ax.set_xticks([0, 10, 20, 30]); ax.margins(0.04)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=2, fontsize=7, columnspacing=1.0)
    save_tiff(fig, "Fig05_noise_estimate")
    return dict(mean_eta=g.mean().round(4).tolist(), mean_actual=a.mean().round(4).tolist())


# ============================================================================ supplementary figures
def figS1(paths):
    # Methods: FigS1_dependency_path
    # 1. The dataset whose first-stop and full-path prefix sizes differ most at 20 % noise (repeat 0, fold 0),
    #    with the T that the leakage-free 5-NN protocol chose for MA-GBFRS on that fold.
    # 2. Value of (14) after each greedy step; open marker: end of the first-stop rule; filled marker:
    #    maximum over the full path.
    d = max(paths, key=lambda k: abs(paths[k]["best"] - paths[k]["first"]))
    p = paths[d]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(1, len(p["path"]) + 1)
    ax.plot(x, p["path"], color="black", lw=1.0, marker=".", ms=3)
    ax.plot(p["first"], p["path"][p["first"] - 1], "o", mfc="white", mec="black", ms=6,
            label=f"First stop ({p['first']} features)")
    ax.plot(p["best"], p["path"][p["best"] - 1], "o", color="black", ms=6,
            label=f"Full-path maximum ({p['best']} features)")
    ax.set_xlabel("Number of features selected"); ax.set_ylabel("Dependency")
    ax.set_title(f"{DS_LABEL[d]}, 20 % label noise"); ax.legend(loc="lower right", fontsize=7); ax.margins(0.04)
    save_tiff(fig, "FigS1_dependency_path")
    return d


def toy_data(seed=3):
    rng = np.random.RandomState(seed)
    X = np.vstack([rng.normal([0.32, 0.45], 0.11, (120, 2)), rng.normal([0.66, 0.55], 0.11, (120, 2))])
    y = np.r_[np.ones(120, int), np.full(120, 2)]
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    return X, y, G.add_label_noise(y, 0.15, np.random.RandomState(seed))


def draw_balls(ax, X, y, balls):
    for b in balls:
        c = X[b].mean(0); r = np.linalg.norm(X[b] - c, axis=1).mean()
        lab = np.bincount(y[b]).argmax()
        ax.add_patch(Circle(c, max(r, 0.006), fill=False, lw=0.7, ec="0.0" if lab == 1 else "0.5",
                            ls="-" if lab == 1 else "--"))
    ax.scatter(*X[y == 1].T, s=6, marker="o", facecolors="white", edgecolors="0.0", linewidths=0.5, zorder=3)
    ax.scatter(*X[y == 2].T, s=7, marker="^", c="0.45", linewidths=0, zorder=3)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def figS2():
    # Methods: FigS2_granulation
    # 1. Two Gaussian classes (120 points each) in two features, scaled to [0, 1]; 15 % of labels flipped
    #    with the label-noise routine of all experiments.
    # 2. (a) GBFRS generator with T = 0.95; (b) MA-GBFRS-PF generator (estimated T, binomial test, alpha = 0.05).
    # 3. Circle: center = member mean, radius = mean member distance; solid = class 1, dashed = class 2.
    import proposed_lib as P
    X, y, yn = toy_data()
    b_t = G.generate_balls(X, yn, 0.95, np.random.RandomState(0))
    b_e = P.generate_balls_estbin(X, yn, np.random.RandomState(0))
    th = P.t_hat(X, yn)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5))
    draw_balls(axs[0], X, yn, b_t); axs[0].set_title(f"(a) Fixed $T$ = 0.95: {len(b_t)} balls")
    draw_balls(axs[1], X, yn, b_e); axs[1].set_title(f"(b) $\\hat{{T}}$ = {th:.2f} with binomial test: {len(b_e)} balls")
    for ax in axs:
        ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
    fig.tight_layout(w_pad=1.0)
    save_tiff(fig, "FigS2_granulation")
    return dict(T_hat=th, n_fixed=len(b_t), n_est=len(b_e))


ABL = [("GBFRS", "$T$", "Distance", "First stop", "GBFRS"),
       ("ABL_path", "$T$", "Distance", "Full path", "Full path only"),
       ("ABL_margin", "$T$", "Margin", "First stop", "Margin only"),
       ("MA-GBFRS", "$T$", "Margin", "Full path", "MA-GBFRS"),
       ("GEN_purity", "$\\hat{T}$, purity split", "Margin", "Full path", "Estimated threshold"),
       ("GEN_gtest", "G-test, overlap split", "Margin", "Full path", "G-test generator"),
       ("MA-GBFRS-PF", "$\\hat{T}$, binomial test", "Margin", "Full path", "MA-GBFRS-PF"),
       ("ALL", "-", "-", "-", "All features")]


def figS_abl(sel, dup):
    # Methods: FigS5_ablation
    # 1. 5-NN accuracy of every variant, averaged over the noise levels of each dataset (zero-flip cells
    #    dropped) and then over the 14 datasets.
    # 2. G = ball generator, M = lower approximation (Distance: GBFRS measure; Margin: margin measure),
    #    S = search rule; filled circle: optimistic protocol; open circle: leakage-free protocol.
    keys = [k for k, *_ in ABL]
    vals = {}
    for tag in ("Opt", "LF"):
        Z = cells(sel, "knn", tag, dup).groupby(level="dataset").mean()
        vals[tag] = Z[keys].mean()
    order = vals["LF"].sort_values().index.tolist()
    lab = {k: (f"{l}  ({g}, {m}, {s})" if k != "ALL" else l) for k, g, m, s, l in ABL}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for i, k in enumerate(order):          # ring (LF) drawn under the dot (Opt): equal values show both
        ax.plot([vals["Opt"][k], vals["LF"][k]], [i, i], color="0.6", lw=0.8, zorder=1)
        ax.plot(vals["LF"][k], i, "o", ms=8, mfc="white", mec="black", mew=0.8, zorder=2,
                label="Leakage-free" if i == 0 else None)
        ax.plot(vals["Opt"][k], i, "o", ms=4, color="black", zorder=3, label="Optimistic" if i == 0 else None)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[k] for k in order], fontsize=7)
    ax.grid(axis="y", color="0.85", lw=0.5); ax.set_xlabel("Mean 5-NN accuracy (%)")
    ax.legend(loc="lower right", fontsize=7)
    save_tiff(fig, "FigS5_ablation")
    return pd.DataFrame(vals)


def figS_wtl(t_opt, t_lf):
    # Methods: FigS3_win_tie_loss
    # 1. Over the 14 datasets, MA-GBFRS minus each method's 5-NN accuracy (dataset means, zero-flip cells
    #    dropped). Win: difference > 0.5 points; tie: within 0.5 points; loss: below -0.5 points.
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, t, ttl in zip(axs, (t_lf, t_opt), ("(a) Leakage-free protocol", "(b) Optimistic protocol")):
        s = t.drop(index="MA-GBFRS")
        s = s.loc[[m for m in ORDER if m in s.index][::-1]]
        wtl = s["W/T/L"].str.split("/", expand=True).astype(int)
        w, tt, l = wtl[0].values, wtl[1].values, wtl[2].values
        yy = np.arange(len(s))
        ax.barh(yy, w, color="0.15", ec="black", lw=0.5, height=0.7, label="MA-GBFRS wins")
        ax.barh(yy, tt, left=w, color="0.75", ec="black", lw=0.5, height=0.7, label="Tie")
        ax.barh(yy, l, left=w + tt, color="white", ec="black", lw=0.5, height=0.7, label="MA-GBFRS loses")
        for i in range(len(s)):
            for start, val, col in ((0, w[i], "white"), (w[i], tt[i], "black"), (w[i] + tt[i], l[i], "black")):
                if val >= 2:
                    ax.text(start + val / 2, i, str(val), ha="center", va="center", fontsize=7, color=col)
        ax.set_xlim(0, 14); ax.set_xticks([0, 7, 14]); ax.set_title(ttl)
        ax.set_xlabel("Datasets ($H$ = 14)")
        ax.set_yticks(yy); ax.set_yticklabels(s.index)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.05))
    fig.tight_layout(w_pad=1.0)
    save_tiff(fig, "FigS3_win_tie_loss")


def figS_time(acc9, cost):
    # Methods: FigS4_accuracy_vs_time
    # 1. Nine original datasets: leakage-free 5-NN accuracy (mean over the dataset means) against the mean
    #    time of one selector run, measured for all selectors on one processor core (time_selectors.py).
    # 2. The time is averaged over the datasets, noise levels and grid values that need their own search;
    #    All features is the dashed line.
    # 3. Panel (b) enlarges the dashed box of panel (a), where the selectors within 1.5 points of
    #    All features lie.
    from matplotlib.patches import ConnectionPatch
    pts = [(m, float(cost.loc[m, "sec"]), float(acc9[m])) for m in ORDER if m != "All features"]
    allf = float(acc9["All features"])
    inbox = [t for t in pts if t[2] >= allf - 1.5]
    bx0, bx1 = min(t[1] for t in inbox) / 1.5, max(t[1] for t in inbox) * 1.4
    by0, by1 = min(t[2] for t in inbox) - 0.3, max(max(t[2] for t in inbox), allf) + 0.3
    # label offsets in points (dx, dy, ha, va); any selector not listed goes to the right of its point
    pos_a = {"FRFS": (-5, 0, "right", "center"), "GBRS": (-5, 0, "right", "center"),
             "FS_NDEM": (0, -5, "center", "top")}
    pos_b = {"MAFRFS": (0, 6, "center", "bottom"), "FAR_FIE": (-6, 0, "right", "center"),
             "HANDI": (0, -6, "center", "top"), "SFW": (0, -6, "center", "top"),
             "FNIB": (-6, 0, "right", "center")}
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.28))
    for ax in (ax_a, ax_b):
        for m, x0, y0 in pts:
            ax.scatter(x0, y0, s=20, c="black" if m.startswith("MA-GBFRS") else "0.6", ec="black", lw=0.5,
                       zorder=3)
        ax.axhline(allf, color="black", ls="--", lw=0.7, zorder=1)
        ax.set_xscale("log"); ax.set_xlabel("Time of one selector run (s, log scale)")
    for ax, sub, pos in ((ax_a, [t for t in pts if t not in inbox], pos_a), (ax_b, inbox, pos_b)):
        for m, x0, y0 in sub:
            dx, dy, ha, va = pos.get(m, (6, 0, "left", "center"))
            ax.annotate(m, (x0, y0), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, va=va,
                        fontweight="bold" if m == "MA-GBFRS" else "normal")
    xa0, xa1 = bx0 / 1.4, max(t[1] for t in pts) * 5                  # every selector stays inside the axis
    ax_a.set_xlim(xa0, xa1); ax_a.set_ylim(min(t[2] for t in pts) - 1.2, by1 + 0.8)
    ax_b.set_xlim(bx0 / 1.1, bx1 * 1.1); ax_b.set_ylim(by0, by1)
    ax_a.add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ls=":", lw=0.8, ec="black"))
    for ya, yb in ((by1, 1.0), (by0, 0.0)):
        fig.add_artist(ConnectionPatch((bx1, ya), (0.0, yb), coordsA="data", coordsB="axes fraction",
                                       axesA=ax_a, axesB=ax_b, color="0.5", lw=0.5, ls=":"))
    ax_a.text(xa1 / 1.1, allf - 0.3, "All features", fontsize=7, ha="right", va="top")
    ax_b.annotate("All features", (1.0, allf), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                  textcoords="offset points", fontsize=7, ha="right", va="bottom")
    ax_a.set_ylabel("Mean 5-NN accuracy (%)")
    ax_a.set_title("(a) All selectors"); ax_b.set_title("(b) Detail of the dotted box")
    save_tiff(fig, "FigS4_accuracy_vs_time")


def figS6(df):
    # Methods: FigS6_T_sensitivity
    # 1. Every grid value of T on every fold (14 datasets x 7 noise levels x 10 folds); 5-NN test accuracy
    #    averaged per T for the three methods that need T.
    # 2. MA-GBFRS-PF needs no T and is drawn as a horizontal line at its mean accuracy.
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    sty = {"MA-GBFRS": STYLE["MA-GBFRS"], "GBFRS": STYLE["GBFRS"],
           "GBFRS_code": dict(color="0.6", ls=":", marker="v", ms=3.5, lw=1.0)}
    out = {}
    for k, st in sty.items():
        s = df[df.method == k].copy(); s["T"] = s.param.astype(float)
        m = s.groupby("T").test_knn.mean() * 100
        out[nm(k)] = m
        ax.plot(m.index, m.values, label=nm(k), **st)
    pf = df[df.method == "MA-GBFRS-PF"].test_knn.mean() * 100
    ax.axhline(pf, color="black", ls="--", lw=0.8, label="MA-GBFRS-PF (no $T$)")
    ax.set_xlabel("Purity threshold $T$"); ax.set_ylabel("Mean 5-NN accuracy (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7); ax.margins(0.04)
    save_tiff(fig, "FigS6_T_sensitivity")
    return pd.DataFrame(out), pf


# ============================================================================ tables
def f2(v):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.2f}"


def fp(p):
    return "-" if p is None or not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def best_bold(df, cols, how):
    """Cells (row, col) holding the best value of each column; how = 'max' or 'min'."""
    out = set()
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().any():
            b = v.max() if how == "max" else v.min()
            out |= {(i, c) for i in df.index[np.isclose(v.fillna(np.nan), b, atol=1e-9) & v.notna()]}
    return out


def test_table(t, methods):
    rows = []
    for m in methods:
        if m not in t.index:
            rows.append([m, "-", "-", "-", "-"]); continue
        r = t.loc[m]
        rows.append([m, f2(r.mean_acc), f2(r.mean_rank), "-" if m == "MA-GBFRS" else r["W/T/L"],
                     "-" if m == "MA-GBFRS" else fp(r.p_holm)])
    return rows


def build_tables(df, sel, dup, eta, published):
    T, B = {}, {}
    # ---- Table I: datasets
    rows = []
    for d in DS:
        X, y = G.load_dataset(d)
        rows.append([DS_LABEL[d], X.shape[0], X.shape[1], len(np.unique(y))])
    T["I"] = ("Datasets", pd.DataFrame(rows, columns=["Dataset", "Samples", "Features", "Classes"]))
    # ---- Table II: methods and grids (checked against the libraries)
    import baselines_lib as BL, mafrfs_lib as MF, gbrs_lib as GB, fnib_lib as FN, sfw_lib as SW, wfrs_lib as WF
    assert [d["w"] for d in BL.BASELINES["FAR_FIE"][1]] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    assert [d["delta"] for d in BL.BASELINES["FS_NDEM"][1]] == [0.04, 0.06, 0.08, 0.1, 0.14, 0.2, 0.3, 0.4]
    assert [d["delta"] for d in BL.BASELINES["HANDI"][1]] == [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    assert len(BL.BASELINES["FNRS"][1]) == 9 and len(MF.GRID) == 24 and len(FN.GRID) == 20 and len(SW.GRID) == 20
    assert [g["delta"] for g in WF.GRID] == [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01]
    assert [g["lbs"] for g in GB.grid(1000)] == [2, 4, 6, 8, 12, 16, 24, 32]
    rows = [["FAR_FIE", REF["FAR_FIE"], "Similarity width w", "0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0"],
            ["FRFS", REF["FRFS"], "None", "-"],
            ["FS_NDEM", REF["FS_NDEM"], "Neighborhood radius δ", "0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30, 0.40"],
            ["FRDMAR", REF["FRDMAR"], "None", "-"],
            ["FNRS", REF["FNRS"], "λ × α", "{0.1, 0.3, 0.5} × {0.5, 0.75, 1.0}"],
            ["HANDI", REF["HANDI"], "Neighborhood radius δ", "0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50"],
            ["GBFRS", REF["GBFRS"], "Purity threshold T", "0.60 to 0.95, step 0.05"],
            ["GBFRS (code)", REF["GBFRS (code)"], "Purity threshold T", "0.60 to 0.95, step 0.05"],
            ["MAFRFS", REF["MAFRFS"], "Pool size × margin × prefix fraction",
             "{2, 3, 4} × {global, local} × {0.3, 0.5, 0.7, 0.9}"],
            ["GBRS", REF["GBRS"], "Lower bound of ball size", "2, 4, 6, 8, 12, 16, 24, 32 (at most 2|A|)"],
            ["FNIB", REF["FNIB"], "δ × λ × prefix fraction", "{0.2, 0.4} × {1.2, 1.6} × {0.1, 0.3, 0.5, 0.7, 0.9}"],
            ["WFRS", REF["WFRS"], "Stopping threshold δ", "0.001 to 0.010, step 0.001"],
            ["SFW", REF["SFW"], "α × k × prefix fraction", "{0.2, 0.4} × {5, 10} × {0.1, 0.3, 0.5, 0.7, 0.9}"],
            ["MA-GBFRS", "Proposed", "Purity threshold T", "0.60 to 0.95, step 0.05"],
            ["MA-GBFRS-PF", "Proposed", "None (T estimated)", "-"]]
    T["II"] = ("Compared methods and parameter grids", pd.DataFrame(rows, columns=["Method", "Source", "Parameter", "Grid"]))
    # ---- Table III: reproduction of GBFRS (authors' protocol)
    r1 = pd.read_csv(os.path.join(RES, "Table_R1_reproduction_vs_paper.csv"))
    pct = lambda v: f"{v * 100:.2f}"
    rows = []
    for d in DS9:
        s = r1[r1.dataset == d]; z = s[s.noise == 0].iloc[0]
        rows.append([DS_LABEL[d], pct(z.paper), pct(z.GBFRS_code_Atext), pct(z.GBFRS_paper_Atext),
                     pct(s.paper.mean()), pct(s.GBFRS_code_Atext.mean()), pct(s.GBFRS_paper_Atext.mean())])
    z0 = r1[r1.noise == 0]
    rows.append(["Average", pct(z0.paper.mean()), pct(z0.GBFRS_code_Atext.mean()), pct(z0.GBFRS_paper_Atext.mean()),
                 pct(r1.paper.mean()), pct(r1.GBFRS_code_Atext.mean()), pct(r1.GBFRS_paper_Atext.mean())])
    T["III"] = ("Reproduction of GBFRS", pd.DataFrame(rows, columns=[
        "Dataset", "0 %: Published", "0 %: Released code", "0 %: As printed",
        "0-30 %: Published", "0-30 %: Released code", "0-30 %: As printed"]))
    # ---- Table IV: ablation (5-NN, dataset level)
    Zs = {tag: cells(sel, "knn", tag, dup).groupby(level="dataset").mean() for tag in ("Opt", "LF")}
    rows = []
    for k, g, m, s, lab in ABL:
        if k in ("GEN_purity", "GEN_gtest"):
            continue
        rows.append([lab, g.replace("$", "").replace("\\hat{T}", "T̂"), m, s,
                     f2(Zs["Opt"][k].mean()), f2(Zs["LF"][k].mean())])
    T["IVa"] = ("Ablation study", pd.DataFrame(rows, columns=["Variant", "G", "M", "S", "Opt: Acc (%)", "LF: Acc (%)"]))
    st = {tag: AN.steps(cells(sel, "knn", tag, dup)) for tag in ("Opt", "LF")}
    rows = []
    for i in range(5):
        o = st["Opt"][st["Opt"].level == "datasets"].iloc[i]; l = st["LF"][st["LF"].level == "datasets"].iloc[i]
        assert o.test == l.test
        rows.append([o.test[0].upper() + o.test[1:], f"{o['diff']:+.2f}", o["W/T/L"], fp(o.p_holm),
                     f"{l['diff']:+.2f}", l["W/T/L"], fp(l.p_holm)])
    T["IVb"] = ("", pd.DataFrame(rows, columns=["Step", "Opt: Δ", "Opt: W/T/L", "Opt: p (Holm)", "LF: Δ", "LF: W/T/L", "LF: p (Holm)"]))
    B["IVb"] = {(i, c) for i in range(5) for c, pc in (("Opt: p (Holm)", "Opt: p (Holm)"), ("LF: p (Holm)", "LF: p (Holm)"))
                if T["IVb"][1].loc[i, pc] not in ("-",) and (T["IVb"][1].loc[i, pc] == "<0.001" or float(T["IVb"][1].loc[i, pc]) < 0.05)}
    B["IVa"] = best_bold(T["IVa"][1], ["Opt: Acc (%)", "LF: Acc (%)"], "max")
    # ---- Table V: 5-NN, dataset level, both protocols
    to, so, _ = tests(sel, dup, "knn", "Opt")
    tl, sl, _ = tests(sel, dup, "knn", "LF")
    ro, rl = test_table(to, ORDER), test_table(tl, ORDER)
    rows = [[a[0]] + a[1:] + b[1:] for a, b in zip(ro, rl)]
    T["V"] = ("5-NN accuracy, mean rank and pairwise tests", pd.DataFrame(rows, columns=[
        "Method", "Opt: Acc (%)", "Opt: Rank", "Opt: W/T/L", "Opt: p (Holm)", "LF: Acc (%)", "LF: Rank", "LF: W/T/L", "LF: p (Holm)"]))
    B["V"] = best_bold(T["V"][1], ["Opt: Acc (%)", "LF: Acc (%)"], "max") | best_bold(T["V"][1], ["Opt: Rank", "LF: Rank"], "min")
    info = {"friedman": {}}
    # ---- Table VI: ranks for 3 classifiers + features kept + time
    rank_cols, tt = {}, {}
    for c in CLFS:
        for tag in ("Opt", "LF"):
            t, s, _ = tests(sel, dup, c, tag)
            tt[(c, tag)] = t
            info["friedman"][f"{c}_{tag}"] = dict(N=s["N"], J=s["J"], chi2=round(float(s["chi2"]), 2),
                                                  p=float(s["p"]), q=round(float(s["q"]), 3), CD=round(float(s["CD"]), 2))
            rank_cols[f"{CLF_LABEL[c]} {tag}"] = [f2(t.loc[m, "mean_rank"]) if m in t.index else "-" for m in ORDER]
    lf = sel["knn"]["LF"].copy(); lf["frac"] = lf.nfeat / lf.dataset.map(lambda d: dims(d)[1])
    kept = lf.groupby("method").frac.mean().rename(index=nm) * 100
    t9 = selector_times()
    rows = []
    for i, m in enumerate(ORDER):
        rows.append([m] + [rank_cols[k][i] for k in rank_cols] +
                    [f"{kept[m]:.1f}" if (m in kept.index and m != "GBRS") else "-",   # GBRS: no LF on 5 sets
                     "-" if m == "All features" else f"{t9[m]:.3f}"])
    T["VI"] = ("Mean ranks for three classifiers, features kept and run time", pd.DataFrame(
        rows, columns=["Method"] + list(rank_cols) + ["Kept (%)", "Time (s)"]))
    B["VI"] = best_bold(T["VI"][1], list(rank_cols), "min")
    # ---- Table VII: comparison with published results, nine datasets
    pub = published.copy()
    if pub.acc.max() <= 1.0:
        pub["acc"] = pub.acc * 100
    pub = pub[pub.dataset.isin(DS9)].groupby(["method", "noise"]).acc.mean().unstack("noise")
    rows = []
    for m in ["FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS"]:
        rows.append([m, REF[m], "Published"] + [f2(v) for v in pub.loc[m].values] + [f2(pub.loc[m].mean())])
    for tag, lab in (("Opt", "Optimistic"), ("LF", "Leakage-free")):
        C = cells(sel, "knn", tag)
        g = C[C.index.get_level_values("dataset").isin(DS9)].groupby("noise").mean()
        for m in ("MA-GBFRS", "MA-GBFRS-PF"):
            rows.append([m, "Proposed", lab] + [f2(v) for v in g[m].values] + [f2(g[m].mean())])
    cols = [f"{int(round(n * 100))} %" for n in NOISE] + ["Mean"]
    T["VII"] = ("Comparison with published results", pd.DataFrame(rows, columns=["Method", "Source", "Protocol"] + cols))
    B["VII"] = best_bold(T["VII"][1], cols, "max")

    # ---- supplementary tables
    S = {}
    for c in CLFS:                                        # S1-S3: accuracy per dataset (dataset means)
        blocks, bold = [], set()
        for tag, lab in (("LF", "Leakage-free"), ("Opt", "Optimistic")):
            Z = cells(sel, c, tag, dup).groupby(level="dataset").mean().reindex(DS)
            if tag == "LF":
                Z.loc[DS_NEW, "GBRS"] = np.nan
            Z = Z[MAIN].rename(columns=nm)
            t = Z.copy(); t.index = [DS_LABEL[d] for d in DS]
            t.loc["Average"] = Z.mean()
            if tag == "LF":
                t.loc["Average", "GBRS"] = np.nan                    # GBRS has LF results on 9 datasets only
            t = t.reset_index().rename(columns={"index": "Dataset"})
            t.insert(0, "Protocol", lab)
            blocks.append(t)
        tab = pd.concat(blocks, ignore_index=True)
        for i in tab.index:                               # best method per row in bold
            v = pd.to_numeric(tab.loc[i, ORDER], errors="coerce")
            bold |= {(i, mm) for mm in ORDER if np.isfinite(v[mm]) and np.isclose(v[mm], v.max())}
        tab[ORDER] = tab[ORDER].apply(lambda col: col.map(lambda v: f2(v) if pd.notna(v) else "-"))
        S[f"acc_{c}"] = (f"{CLF_LABEL[c]} accuracy (%) per dataset", tab, bold)
    for c in ("cart", "svm"):                             # S4-S5: tests for CART and SVM
        ro, rl = test_table(tt[(c, "Opt")], ORDER), test_table(tt[(c, "LF")], ORDER)
        tab = pd.DataFrame([[a[0]] + a[1:] + b[1:] for a, b in zip(ro, rl)], columns=T["V"][1].columns)
        S[f"tests_{c}"] = (f"{CLF_LABEL[c]} accuracy, mean rank and pairwise tests", tab,
                           best_bold(tab, ["Opt: Acc (%)", "LF: Acc (%)"], "max") | best_bold(tab, ["Opt: Rank", "LF: Rank"], "min"))
    t9g, s9g, _ = tests(sel, dup, "knn", "LF", methods=MAIN)  # S6: leakage-free with GBRS, its nine datasets
    tab = pd.DataFrame([[r[0]] + r[1:] for r in test_table(t9g, ORDER)],
                       columns=["Method", "Acc (%)", "Rank", "W/T/L", "p (Holm)"])
    S["lf_gbrs"] = ("Leakage-free 5-NN comparison including GBRS", tab,
                    best_bold(tab, ["Acc (%)"], "max") | best_bold(tab, ["Rank"], "min"))
    info["lf_gbrs"] = dict(N=s9g["N"], J=s9g["J"], chi2=round(float(s9g["chi2"]), 2), p=float(s9g["p"]), CD=round(float(s9g["CD"]), 2))
    tco, sco, _ = tests(sel, dup, "knn", "Opt", level="cells")    # S7: cell level
    tcl, scl, _ = tests(sel, dup, "knn", "LF", level="cells")
    ro, rl = test_table(tco, ORDER), test_table(tcl, ORDER)
    tab = pd.DataFrame([[a[0]] + a[1:] + b[1:] for a, b in zip(ro, rl)], columns=T["V"][1].columns)
    S["cells"] = ("Cell-level 5-NN tests", tab,
                  best_bold(tab, ["Opt: Acc (%)", "LF: Acc (%)"], "max") | best_bold(tab, ["Opt: Rank", "LF: Rank"], "min"))
    info["cells"] = dict(opt_N=sco["N"], lf_N=scl["N"])
    for tag, lab in (("Opt", "optimistic"), ("LF", "leakage-free")):   # S8-S21: per noise, mean +- SD
        z = sel["knn"][tag]
        g = z.groupby(["noise", "dataset", "method"]).acc
        mean, sd = g.mean().unstack("method"), g.std().unstack("method")
        for nz in NOISE:
            mt, sdt = mean.loc[nz].reindex(DS)[MAIN], sd.loc[nz].reindex(DS)[MAIN]
            if tag == "LF":
                mt.loc[DS_NEW, "GBRS"] = np.nan; sdt.loc[DS_NEW, "GBRS"] = np.nan
            tab = mt.copy().astype(object)
            bold = set()
            for i, d in enumerate(DS):
                v = mt.loc[d]
                for mm in MAIN:
                    tab.loc[d, mm] = "-" if pd.isna(v[mm]) else f"{v[mm]:.2f} ± {sdt.loc[d, mm]:.2f}"
                    if pd.notna(v[mm]) and np.isclose(v[mm], v.max()):
                        bold.add((i, nm(mm)))
            tab.columns = ORDER; tab.index = [DS_LABEL[d] for d in DS]
            tab = tab.reset_index().rename(columns={"index": "Dataset"})
            S[f"noise_{tag}_{int(round(nz * 100)):02d}"] = (
                f"5-NN accuracy (%) at {int(round(nz * 100))} percent label noise, {lab} protocol", tab, bold)
    # ---- ablation steps for CART and SVM
    rows = []
    for c in ("cart", "svm"):
        st = {tag: AN.steps(cells(sel, c, tag, dup)) for tag in ("LF", "Opt")}
        l, o = (st[t][st[t].level == "datasets"].reset_index(drop=True) for t in ("LF", "Opt"))
        for i in range(len(l)):
            rows.append([CLF_LABEL[c], l.test[i][0].upper() + l.test[i][1:], f"{l['diff'][i]:+.2f}", l["W/T/L"][i], fp(l.p_holm[i]),
                         f"{o['diff'][i]:+.2f}", o["W/T/L"][i], fp(o.p_holm[i])])
    tab = pd.DataFrame(rows, columns=["Classifier", "Step", "LF: Δ", "LF: W/T/L", "LF: p (Holm)", "Opt: Δ", "Opt: W/T/L", "Opt: p (Holm)"])
    S["steps"] = ("Ablation steps with CART and SVM", tab,
                  {(i, c) for i in tab.index for c in ("LF: p (Holm)", "Opt: p (Holm)")
                   if tab.loc[i, c] == "<0.001" or float(tab.loc[i, c]) < 0.05})
    # ---- 5-NN results when equal distances are broken at random (written by check_ties.py)
    V2 = os.path.join(ROOT, "results", "v2")
    tie = pd.read_csv(os.path.join(V2, "tie_check.csv")); tie = tie[tie.ties == "random"].set_index(["protocol", "method"])
    cols, rows = ["Acc (%)", "Rank", "W/T/L", "p (Holm)"], []
    for k in MAIN:
        r = [nm(k)]
        for tag in ("LF", "Opt"):
            if (tag, k) not in tie.index:
                r += ["-"] * 4; continue
            v = tie.loc[(tag, k)]
            r += [f2(v.mean_acc), f2(v.mean_rank)] + (["-", "-"] if k == "MA-GBFRS" else [v.WTL, fp(v.p_holm)])
        rows.append(r)
    tab = pd.DataFrame(rows, columns=["Method"] + [f"{t}: {c}" for t in ("LF", "Opt") for c in cols])
    S["ties"] = ("5-NN accuracy, mean rank and tests with distance ties broken at random", tab,
                 best_bold(tab, ["Opt: Acc (%)", "LF: Acc (%)"], "max") | best_bold(tab, ["Opt: Rank", "LF: Rank"], "min"))
    ts = pd.read_csv(os.path.join(V2, "tie_check_steps.csv")); ts = ts[ts.ties == "random"]
    lab = {("ABL_path", "GBFRS"): "Full path vs GBFRS", ("ABL_margin", "GBFRS"): "Margin vs GBFRS",
           ("MA-GBFRS", "ABL_path"): "Margin added to full path", ("MA-GBFRS", "ABL_margin"): "Full path added to margin",
           ("MA-GBFRS", "ALL"): "MA-GBFRS vs all features"}
    rows = []
    for k, name in lab.items():
        v = {t: ts[(ts.protocol == t) & (ts.variant == k[0]) & (ts.without == k[1])].iloc[0] for t in ("LF", "Opt")}
        rows.append([name] + [x for t in ("LF", "Opt") for x in (f"{v[t].gain:+.2f}", f"{v[t].median_gain:+.2f}", fp(v[t].p_holm))])
    tab = pd.DataFrame(rows, columns=["Step"] + [f"{t}: {c}" for t in ("LF", "Opt") for c in ("Δ", "Median Δ", "p (Holm)")])
    S["ties_steps"] = ("5-NN ablation steps with distance ties broken at random", tab,
                       {(i, c) for i in tab.index for c in ("LF: p (Holm)", "Opt: p (Holm)")
                        if tab.loc[i, c] == "<0.001" or float(tab.loc[i, c]) < 0.05})
    return arrange(T, B, S) + (info,)


def arrange(T, B, S):
    """Number the tables in the order in which the paper cites them and put the leakage-free columns first."""
    def lf_first(t):
        cols, lf = list(t.columns), [c for c in t.columns if c.startswith("LF:")]
        opt = [c for c in cols if c.startswith("Opt:")]
        return t[[c for c in cols if c not in lf + opt] + lf + opt] if lf and opt else t
    pub = T["VII"][1]
    order = [i for p in ("Published", "Leakage-free", "Optimistic") for i in pub.index[pub.Protocol == p]]
    pub_bold = {(order.index(i), c) for i, c in B["VII"]}
    rk = T["VI"][1][["Method"] + [f"{c} {p}" for c in ("5-NN", "CART", "SVM") for p in ("LF", "Opt")] + ["Kept (%)", "Time (s)"]]
    Tn = {"I": T["I"], "II": T["II"], "III": (T["V"][0], lf_first(T["V"][1])), "IV": (T["VI"][0], rk),
          "Va": (T["IVa"][0], lf_first(T["IVa"][1])), "Vb": ("", lf_first(T["IVb"][1])),
          "VI": (T["VII"][0], pub.loc[order].reset_index(drop=True))}
    Bn = {"III": B["V"], "IV": B["VI"], "Va": B["IVa"], "Vb": B["IVb"], "VI": pub_bold}
    S = dict(S); S["reproduction"] = (T["III"][0], T["III"][1], set())
    nz = [f"{int(round(n * 100)):02d}" for n in NOISE]
    keys = (["reproduction", "acc_knn", "lf_gbrs", "cells"] + [f"noise_LF_{n}" for n in nz] + [f"noise_Opt_{n}" for n in nz]
            + ["acc_cart", "acc_svm", "tests_cart", "tests_svm", "steps", "ties", "ties_steps"])
    assert set(keys) == set(S), set(keys) ^ set(S)
    return Tn, Bn, {k: (S[k][0], lf_first(S[k][1]), S[k][2]) for k in keys}


# ============================================================================ Word output
def _word_mode(doc):
    """Mark the file as a current Word document (python-docx leaves it in compatibility mode)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    st = doc.settings.element
    c = st.find(qn("w:compat"))
    if c is None:
        c = OxmlElement("w:compat")
        ref = next((e for e in st if e.tag in {qn("w:" + t) for t in ("docVars", "rsids", "themeFontLang", "clrSchemeMapping", "shapeDefaults",
                                                                       "decimalSymbol", "listSeparator")} or e.tag.endswith("}mathPr")), None)
        st.append(c) if ref is None else ref.addprevious(c)
    x = OxmlElement("w:compatSetting")
    for k, v in (("name", "compatibilityMode"), ("uri", "http://schemas.microsoft.com/office/word"), ("val", "15")):
        x.set(qn("w:" + k), v)
    c.append(x)


def _docx():
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_TAB_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    return locals()


def add_table(doc, df, size, bold=frozenset(), total_width=None):
    D = _docx(); Pt, WD_ALIGN_PARAGRAPH = D["Pt"], D["WD_ALIGN_PARAGRAPH"]
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
    t.alignment = D["WD_TABLE_ALIGNMENT"].CENTER
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]; cell.text = ""
        r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(size)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, (_, row) in enumerate(df.iterrows()):
        cells_ = t.add_row().cells
        for j, (c, v) in enumerate(zip(df.columns, row.values)):
            s = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
            cells_[j].text = ""
            r = cells_[j].paragraphs[0].add_run(s); r.font.size = Pt(size)
            r.bold = (i, c) in bold
            cells_[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    trPr = t.rows[0]._tr.get_or_add_trPr(); h = D["OxmlElement"]("w:tblHeader"); h.set(D["qn"]("w:val"), "true")
    trPr.append(h)
    if total_width:                                  # column widths from the longest entry of each column
        qn, OX = D["qn"], D["OxmlElement"]
        wts = []
        for j, c in enumerate(df.columns):
            head = max((len(w) for w in str(c).split()), default=1)
            body = max((len(str(v)) for v in df.iloc[:, j]), default=1)
            if str(c).isupper():                     # method names in capitals are wider than digits
                head = min(1.5 * head, 12)
            wts.append(max(head, body) + (4.0 if c == "Dataset" else 1.5))
        widths = [total_width * w / sum(wts) for w in wts]
        t.autofit = False                            # python-docx writes <w:tblLayout w:type="fixed"/>
        tblPr = t._tbl.tblPr
        mar = OX("w:tblCellMar")                     # narrower cell padding (58 twips each side)
        for side in ("left", "right"):
            e = OX(f"w:{side}"); e.set(qn("w:w"), "58"); e.set(qn("w:type"), "dxa"); mar.append(e)
        look = tblPr.find(qn("w:tblLook"))
        if look is not None:
            look.addprevious(mar)                    # schema order: ... tblLayout, tblCellMar, tblLook
        else:
            tblPr.append(mar)
        for j, gc in enumerate(t._tbl.tblGrid.gridCol_lst):
            gc.w = D["Inches"](widths[j])
        for row in t.rows:
            for j, cell in enumerate(row.cells):
                cell.width = D["Inches"](widths[j])
    return t


def caption(doc, lines, size=8):
    D = _docx()
    for k, s in enumerate(lines):
        p = doc.add_paragraph(); p.alignment = D["WD_ALIGN_PARAGRAPH"].CENTER
        p.paragraph_format.space_after = D["Pt"](0 if k < len(lines) - 1 else 3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(s); r.font.size = D["Pt"](size)


def landscape(sec):
    D = _docx()
    sec.orientation = D["WD_ORIENT"].LANDSCAPE
    if sec.page_width < sec.page_height:
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for s in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, s, D["Inches"](0.6))


def write_main_tables(T, B, path):
    D = _docx(); doc = D["Document"]()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = D["Pt"](8)
    landscape(doc.sections[0])
    for num, key in (("I", "I"), ("II", "II"), ("III", "III"), ("IV", "IV"), ("V", "Va"), (None, "Vb"), ("VI", "VI")):
        title, df = T[key]
        if num:
            caption(doc, [f"TABLE {num}", title.upper()])
        if key == "Va":
            caption(doc, ["(a) Mean 5-NN accuracy over the 14 datasets"])
        if key == "Vb":
            caption(doc, ["(b) Each change tested against the variant without it"])
        add_table(doc, df, 8, B.get(key, set()), total_width=9.8)
        doc.add_paragraph()
    _word_mode(doc); doc.save(path)


def add_proofs(doc):
    """Section S-I, written in supplement_proofs.md, with its equations converted to Word equations by pandoc."""
    import copy, shutil, subprocess, tempfile
    D = _docx(); Pt, qn = D["Pt"], D["qn"]
    if shutil.which("pandoc") is None:
        doc.add_paragraph("Section S-I is in code/supplement_proofs.md (install pandoc to include it here)."); return
    tmp = os.path.join(tempfile.mkdtemp(), "proofs.docx")
    subprocess.run(["pandoc", os.path.join(HERE, "supplement_proofs.md"), "-o", tmp], check=True)
    body = doc.element.body
    for src in D["Document"](tmp).paragraphs:
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(6)
        p.alignment = D["WD_ALIGN_PARAGRAPH"].JUSTIFY
        for el in src._p:
            if el.tag != qn("w:pPr"):
                p._p.append(copy.deepcopy(el))
        eq = src.text.strip()                                    # display equation: centered, number at the right
        if "\t" in src.text or eq.startswith("(S"):
            p.alignment = D["WD_ALIGN_PARAGRAPH"].LEFT
            st = p.paragraph_format.tab_stops
            st.add_tab_stop(D["Inches"](3.45), D["WD_TAB_ALIGNMENT"].CENTER); st.add_tab_stop(D["Inches"](6.9), D["WD_TAB_ALIGNMENT"].RIGHT)
    assert body is not None


FIGS_S = [("FigS1_dependency_path", "Dependency along the greedy path.", 3.5),
          ("FigS2_granulation", "Granular balls on a toy set with 15 percent label noise.", 6.5),
          ("FigS3_win_tie_loss", "Wins, ties and losses of MA-GBFRS.", 6.5),
          ("FigS4_accuracy_vs_time", "Accuracy against run time.", 6.5),
          ("FigS5_ablation", "Ablation variants.", 4.6),
          ("FigS6_T_sensitivity", "Accuracy against the purity threshold T.", 3.5)]


AUTHORS = "Sibghatullah I. Khan, Amir Hussain, Usman Qamar, Kaizhu Huang, and Aihua Zheng"
NOTE_05 = ("On Zoo and Libras, no label is changed at 5 percent, because the number of changed labels is rounded down within "
           "each class, so these rows equal those of 0 percent.")


def write_supplement(S, path, title):
    D = _docx(); Pt, Inches, WD_ALIGN_PARAGRAPH = D["Pt"], D["Inches"], D["WD_ALIGN_PARAGRAPH"]
    doc = D["Document"]()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(D["qn"]("w:eastAsia"), "Times New Roman")
    sec = doc.sections[0]
    for s in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, s, Inches(0.8))
    for txt, size, after in (("Supplementary Material", 14, 4), (title, 12, 4), (AUTHORS, 10, 8)):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(after)
        r = p.add_run(txt); r.font.size = Pt(size); r.bold = size == 14
    p = doc.add_paragraph(); r = p.add_run("S-I. Proofs of Propositions 1 to 4"); r.bold = True
    add_proofs(doc)
    p = doc.add_paragraph(); r = p.add_run("Supplementary Figures"); r.bold = True
    for i, (f, cap, w) in enumerate(FIGS_S, 1):
        im = Image.open(os.path.join(OUT, f + ".tiff"))
        im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "PNG", dpi=(600, 600)); buf.seek(0)
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(buf, width=Inches(w))
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(14)
        r = p.add_run(f"Fig. S{i}. {cap}"); r.font.size = Pt(9)
    sec = doc.add_section(D["WD_SECTION"].NEW_PAGE); landscape(sec)
    p = doc.add_paragraph(); r = p.add_run("Supplementary Tables"); r.bold = True
    used = 0.35                                      # inches filled on the page; a table that does not fit starts a new page
    for i, (key, (cap, df, bold)) in enumerate(S.items(), 1):
        wide = df.shape[1] > 10
        need = 0.65 + (0.12 if wide else 0.135) * (len(df) + (2 if wide else 1))
        new = used + need > 7.2
        used = need if new else used + need
        first = len(doc.paragraphs)
        caption(doc, [f"TABLE S{i}", cap.upper()])
        doc.paragraphs[first].paragraph_format.page_break_before = new
        if i > 1 and not new:
            doc.paragraphs[first].paragraph_format.space_before = Pt(14)
        t = add_table(doc, df, 6.5 if wide else 7.5, bold, total_width=10.0 if wide else 9.8)
        for row in t.rows[:-1]:
            for cell in row.cells:
                cell.paragraphs[0].paragraph_format.keep_with_next = True
        if key in ("noise_LF_05", "noise_Opt_05"):
            for cell in t.rows[-1].cells:
                cell.paragraphs[0].paragraph_format.keep_with_next = True
            p = doc.add_paragraph(); r = p.add_run(NOTE_05); r.font.size = Pt(8); p.paragraph_format.space_before = Pt(3); used += 0.25
    _word_mode(doc); doc.save(path)


CAPTIONS = [
    ("Fig. 1", "Fig01_methodology", "Overall methodology of the study."),
    ("Fig. 2", "Fig02_margin", "Lower approximation of GBFRS and the radius-purity margin."),
    ("TABLE I", "Table_I", "Datasets."),
    ("TABLE II", "Table_II", "Compared methods and parameter grids."),
    ("TABLE III", "Table_III", "5-NN accuracy, mean rank and pairwise tests."),
    ("Fig. 3", "Fig03_critical_difference", "Critical-difference diagrams of the 5-NN accuracy."),
    ("Fig. 4", "Fig04_accuracy_vs_noise", "Mean 5-NN accuracy against label noise."),
    ("TABLE IV", "Table_IV", "Mean ranks for three classifiers, features kept and run time."),
    ("TABLE V", "Table_V", "Ablation study."),
    ("Fig. 5", "Fig05_noise_estimate", "Estimated impurity against actual label noise."),
    ("TABLE VI", "Table_VI", "Comparison with published results."),
] + [(f"Fig. S{i}", f, c) for i, (f, c, _) in enumerate(FIGS_S, 1)]


TITLE = "Margin-Aware Granular-Ball Fuzzy Rough Sets for Robust Feature Selection Under Label Noise"


def main():
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    df, sel, dup, flips = load()
    published = pd.read_csv(os.path.join(ROOT, "data", "gbfrs_published_table2.csv"))
    info = dict(dropped_cells=sorted([list(map(str, c)) for c in dup]))
    eta = check_eta(); eta.to_csv(os.path.join(OUT, "data", "check_eta_hat.csv"), index=False)
    paths = check_paths(sel)
    pd.DataFrame([dict(dataset=d, T=v["T"], first_stop=v["first"], path_max=v["best"], path_len=len(v["path"]),
                       nfeat_job=v["nfeat_job"], matches_job=v["matches_job"], matches_rerun=v["matches_rerun"])
                  for d, v in paths.items()]
                 ).to_csv(os.path.join(OUT, "data", "check_dependency_path.csv"), index=False)
    T, B, S, info_t = build_tables(df, sel, dup, eta, published)
    info.update(info_t)
    fig01(); fig02()
    info["accuracy_vs_noise"] = {k: v.round(2).to_dict() for k, v in fig_noise(sel).items()}
    to, _, _ = tests(sel, dup, "knn", "Opt"); tl, _, _ = tests(sel, dup, "knn", "LF")
    info["critical_difference"] = fig_cd(to, tl, 14)
    info["fig05"] = fig05(eta)
    info["figS1_dataset"] = figS1(paths)
    info["figS2_toy"] = figS2()
    info["ablation_variants"] = figS_abl(sel, dup).round(2).to_dict()
    figS_wtl(to, tl)
    t9 = selector_times().to_frame("sec")
    Z9 = cells(sel, "knn", "LF", dup)
    acc9 = Z9[Z9.index.get_level_values("dataset").isin(DS9)].groupby(level="dataset").mean().mean().rename(index=nm)
    figS_time(acc9, t9)
    s6, pf = figS6(df); info["figS6"] = dict(curves=s6.round(2).to_dict(), pf=round(float(pf), 2))
    for key, (title, tab) in T.items():
        tab.to_csv(os.path.join(OUT, f"Table_{key}.csv"), index=False)
    for i, (key, (cap, tab, _)) in enumerate(S.items(), 1):
        tab.to_csv(os.path.join(OUT, "data", f"Table_S{i}_{key}.csv"), index=False)
    write_main_tables(T, B, os.path.join(OUT, "Tables_main.docx"))
    write_supplement(S, os.path.join(OUT, "Supplementary_Material.docx"), TITLE)
    with open(os.path.join(OUT, "captions.txt"), "w") as fh:
        for lab, f, cap in CAPTIONS:
            fh.write(f"{lab}. {cap}    [{f}]\n")
        for i, (key, (cap, _, _)) in enumerate(S.items(), 1):
            fh.write(f"TABLE S{i}. {cap}.    [{key}]\n")
    json.dump(info, open(os.path.join(OUT, "data", "info.json"), "w"), indent=1, default=float)
    return dict(T=T, B=B, S=S, info=info, paths=paths, eta=eta)


if __name__ == "__main__":
    main()
    print("assets written to", OUT)
