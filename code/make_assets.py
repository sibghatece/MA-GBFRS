"""
make_assets.py  -  figures and tables of the paper

Reads the fold-level result files in ../results (no method is re-run except three light checks):
  final_all_folds.csv        leakage-free nested protocol (run_final.py)
  optim_all_folds.csv        optimistic protocol, every grid value (run_optimistic.py)
  protoB_ablation_folds.csv  development-fold ablation of the M and S changes (run_proposed.py)
  Table_R1_reproduction_vs_paper.csv  reproduction of GBFRS (gbfrs_summarise.py)
  ../data/gbfrs_published_table2.csv  accuracies printed in Table II of the GBFRS paper (written by this
                                      script from the paper text if a path to it is given, otherwise read as is)
The three light checks need gbfrs_lib.py, proposed_lib.py and ../data:
  (a) noise-rate estimate eta_hat on every training fold, (b) dependency along the greedy path,
  (c) toy granular balls for the schematic.

Method names used in the paper:
  MA-GBFRS     = M + S with purity threshold T (run key MS_tunedT)
  MA-GBFRS-PF  = M + S with estimated T_hat and binomial-test splitting (run key Proposed)

Usage:  python make_assets.py [path/to/gbfrs_paper_text.txt]
Output: ../assets  (Fig01-Fig05 and FigS1-FigS6 as 1200-dpi greyscale TIFF, SVG in assets/svg and PNG in
        assets/preview; Tables_I-VI.docx, Supp_Tables.docx, one CSV per table, captions.txt, assets/data)
"""
import io
import os
import re
import sys
import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, friedmanchisquare
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
OUT = os.path.join(ROOT, "assets")
DPI = 1200

NOISE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
DS = ["zoo", "lymphography", "primary-tumor", "balance-scale", "iono", "Diabetes", "wdbc", "audit_risk", "wine"]
DS_LABEL = {"zoo": "Zoo", "lymphography": "Lymphography", "primary-tumor": "Primary-tumor",
            "balance-scale": "Balance-scale", "iono": "Ionosphere", "Diabetes": "Diabetes",
            "wdbc": "WDBC", "audit_risk": "Audit-risk", "wine": "Wine"}
KEY2NAME = {"ALL": "All features", "FRFS": "FRFS", "FAR_FIE": "FAR_FIE", "FS_NDEM": "FS_NDEM",
            "FRDMAR": "FRDMAR", "FNRS": "FNRS", "HANDI": "HANDI", "GBFRS_code": "GBFRS (code)",
            "GBFRS": "GBFRS", "MS_tunedT": "MA-GBFRS", "Proposed": "MA-GBFRS-PF"}
ORDER = list(KEY2NAME.values())            # the 11 methods compared in the paper
BASE = [m for m in ORDER if m != "MA-GBFRS"]
REF = {"FRFS": "Jensen and Shen, 2009", "FAR_FIE": "Hu et al., 2006", "FS_NDEM": "Hu et al., 2010",
       "FRDMAR": "Chen and Zhao, 2010", "FNRS": "Wang et al., 2016", "HANDI": "Wang et al., 2018",
       "GBFRS": "Lian et al., 2026", "GBFRS (code)": "Lian et al., 2026 (released code)"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlelocation": "left", "xtick.direction": "out", "ytick.direction": "out",
    "mathtext.fontset": "stix", "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


# ============================================================================ data
def load_cells():
    """Per dataset x noise x method mean accuracy over the 10 folds, for both protocols."""
    op = pd.read_csv(os.path.join(RES, "optim_all_folds.csv"))
    op["param"] = op["param"].fillna("").astype(str)
    pm = op.groupby(["dataset", "noise", "method", "param"]).acc.mean().reset_index()
    best = pm.loc[pm.groupby(["dataset", "noise", "method"]).acc.idxmax()]
    rows_o = op.merge(best[["dataset", "noise", "method", "param"]], on=["dataset", "noise", "method", "param"])
    fn = pd.read_csv(os.path.join(RES, "final_all_folds.csv"))
    out = {}
    for tag, df in (("opt", rows_o), ("lf", fn)):
        df = df[df.method.isin(KEY2NAME)].copy()
        df["method"] = df.method.map(KEY2NAME)
        out[tag + "_folds"] = df
        out[tag] = df.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")[ORDER]
    out["best_params"] = best
    out["op_all"] = op
    out["fn"] = fn
    return out


def stats(cell):
    """Mean accuracy, mean rank, W/T/L (tie band 0.005), Wilcoxon p vs MA-GBFRS, Friedman."""
    ranks = cell.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
    rows = []
    for m in ORDER:
        d = cell["MA-GBFRS"] - cell[m]
        p = wilcoxon(cell["MA-GBFRS"], cell[m]).pvalue if m != "MA-GBFRS" else np.nan
        rows.append(dict(method=m, mean_acc=cell[m].mean(), mean_rank=ranks[m].mean(), diff=d.mean(),
                         W=int((d > 0.005).sum()), T=int((d.abs() <= 0.005).sum()), L=int((d < -0.005).sum()),
                         p=p))
    chi, pf = friedmanchisquare(*[cell[m].values for m in ORDER])
    return pd.DataFrame(rows).set_index("method"), ranks, chi, pf


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164, 11: 3.219, 12: 3.268}           # Demsar (2006), Table 5(a)


def parse_published(path):
    """Table II of the GBFRS paper: accuracy (first number of 'mean +- x') for six methods,
    seven noise levels, ten datasets; the tenth (Parkinson_Multiple) is not used here."""
    txt = open(path, encoding="utf-8").read()
    start = txt.index("OF ACCURACY BETWEEN DIFFERENT METHODS")     # title is extracted as "C OMPARISON ..."
    blk = txt[start:txt.index("TABLE III", start)]
    meth = ["FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS"]
    rows, k = [], 0
    for line in blk.splitlines():
        s = line.strip()
        name = next((m for m in meth if s.startswith(m)), None)
        if name is None:
            continue
        s = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", s[len(name):])
        vals = [float(a) for a, _ in re.findall(r"(\d+\.\d+|\d+)\s*±\s*(\d+\.?\d*)", s)]
        if len(vals) != 10:
            raise ValueError(f"{name}: {len(vals)} values in '{line}'")
        noise = NOISE[k // 6]; k += 1
        for d, v in zip(DS, vals[:9]):
            rows.append(dict(method=name, noise=noise, dataset=d, acc=v))
    if k != 42:
        raise ValueError(f"expected 42 method rows, found {k}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- light checks
def check_eta():
    """(a) eta_hat (leave-one-out 5-NN disagreement) on each training fold of repeat 0."""
    import gbfrs_lib as G
    import proposed_lib as P
    from sklearn.model_selection import RepeatedStratifiedKFold
    rows = []
    for d in DS:
        X, y = G.load_dataset(d)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777)
        for k, (tr, te) in enumerate(cv.split(X, y)):
            rep, fold = divmod(k, 5)
            if rep:
                break
            Xtr = G.minmax_fit(X[tr])(X[tr])
            for r in NOISE:
                ytr = G.add_label_noise(y[tr], r, np.random.RandomState(7919 * rep + 31 * fold + int(r * 100) + 777))
                rows.append(dict(dataset=d, noise=r, fold=fold, eta_hat=P.estimate_eta(Xtr, ytr),
                                 actual=float(np.mean(ytr != y[tr]))))
    return pd.DataFrame(rows)


def dependency_path(X, y, balls, measure):
    """Dependency value after each greedy step, as in proposed_lib._select (full path)."""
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

    def dep(D2, S2, k):
        D = np.sqrt(D2)
        if measure == "paper":
            F = np.where(other, D, np.inf); mn = F.min(1); mn[~np.isfinite(mn)] = 0
            return float(np.sum(W * mn / np.sqrt(k)))
        R = np.bincount(owner, weights=np.sqrt(S2), minlength=m) / nb
        Q = D / (D + R[:, None] + R[None, :] + 1e-12)
        F = np.where(other, Q, np.inf); mn = F.min(1); mn[~np.isfinite(mn)] = 0
        return float(np.sum(W * Pp * mn))

    rest, path = list(range(d)), []
    D2 = np.zeros((m, m)); S2 = np.zeros(len(y)); nsel = 0
    while rest:
        vals = [dep(D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2, S2 + diff2[:, a], nsel + 1) for a in rest]
        j = int(np.argmax(vals)); a = rest[j]
        D2 = D2 + (C[:, a][:, None] - C[:, a][None, :]) ** 2; S2 = S2 + diff2[:, a]
        rest.remove(a); path.append(vals[j]); nsel += 1
    return np.array(path)


def check_paths():
    """(b) dependency path (ratio measure, purity T picked for MA-GBFRS on that fold) for every
    dataset at 20 % noise, repeat 0, fold 0; reports the first-stop and the argmax prefix sizes."""
    import gbfrs_lib as G
    from sklearn.model_selection import RepeatedStratifiedKFold
    fn = pd.read_csv(os.path.join(RES, "final_all_folds.csv"))
    out = {}
    for d in DS:
        X, y = G.load_dataset(d)
        tr, te = next(iter(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(X, y)))
        Xtr = G.minmax_fit(X[tr])(X[tr])
        ytr = G.add_label_noise(y[tr], 0.20, np.random.RandomState(0 + 0 + 20 + 777))
        T = float(json.loads(fn.query("method=='MS_tunedT' and dataset==@d and noise==0.2 and rep==0 and fold==0")
                             .param.iloc[0]))
        balls = G.generate_balls(Xtr, ytr, T, np.random.RandomState(0))
        p = dependency_path(Xtr, ytr, balls, "ratio")
        first = next((i for i in range(1, len(p)) if p[i] <= p[i - 1]), len(p))   # features kept at first stop
        out[d] = dict(path=p, first=first, best=int(np.argmax(p)) + 1, T=T)
    return out


# ============================================================================ figure helpers
def save_tiff(fig, name):
    """1200-dpi greyscale TIFF (LZW), SVG in assets/svg, and a 300-dpi PNG preview in assets/preview."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    Image.open(buf).convert("L").save(os.path.join(OUT, name + ".tiff"), dpi=(DPI, DPI), compression="tiff_lzw")
    os.makedirs(os.path.join(OUT, "svg"), exist_ok=True)
    fig.savefig(os.path.join(OUT, "svg", name + ".svg"), format="svg")   # vector copy; text kept as paths
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    fig.savefig(os.path.join(OUT, "preview", name + ".png"), dpi=300)


STYLE = {  # greyscale identity of each method in the line plots
    "MA-GBFRS": dict(color="0.0", ls="-", marker="o", lw=1.6, ms=4, mfc="0.0"),
    "MA-GBFRS-PF": dict(color="0.0", ls="--", marker="s", lw=1.2, ms=3.5, mfc="white"),
    "GBFRS": dict(color="0.45", ls="-", marker="^", lw=1.0, ms=3.5, mfc="0.45"),
    "HANDI": dict(color="0.45", ls="--", marker="D", lw=1.0, ms=3, mfc="white"),
    "FAR_FIE": dict(color="0.45", ls=":", marker="v", lw=1.0, ms=3.5, mfc="0.45"),
    "All features": dict(color="0.7", ls="-", marker="x", lw=1.0, ms=3.5, mfc="0.7"),
}


def box(ax, x, y, w, h, text, fs=7.5, bold=False, lw=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc="white", ec="black", lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="black",
                                 shrinkA=0, shrinkB=0))


# ============================================================================ figures
def fig01():
    # Methods: Fig01.tiff
    # 1. Block diagram of the study; no data are plotted.
    fig, ax = plt.subplots(figsize=(3.5, 5.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    W, GAP = 0.94, 0.022
    steps = [(0.045, "Nine UCI datasets"),
             (0.062, "Stratified 5-fold split (2 repeats), min-max scaling\nfitted on the training fold"),
             (0.062, "Label noise injected into training labels only\n(0, 5, 10, 15, 20, 25 and 30 %)"),
             (0.105, "Granular-ball generation\nMA-GBFRS: purity threshold T\n"
                     "MA-GBFRS-PF: $\\hat{T}$ = 1 − leave-one-out 5-NN\ndisagreement, binomial-test and overlap splitting"),
             (0.062, "Lower approximation with radius-purity margin\n"
                     "$p_t\\,d_{st}/(d_{st}+r_s+r_t)$ (change M)"),
             (0.062, "Greedy forward search over the full path; keep\nthe prefix with maximum dependency (change S)"),
             (0.045, "Selected feature subset"),
             (0.045, "5-NN classifier on the clean test fold")]
    y = 0.995; cents = []
    for h, t in steps:
        yc = y - h / 2; box(ax, 0.5, yc, W, h, t); cents.append((yc, h)); y -= h + GAP
    for (y1, h1), (y2, h2) in zip(cents[:-1], cents[1:]):
        arrow(ax, (0.5, y1 - h1 / 2), (0.5, y2 + h2 / 2))
    y_last = cents[-1][0] - cents[-1][1] / 2
    hp = 0.082; yp = y_last - 0.03 - hp / 2
    for xc, t in ((0.255, "Optimistic protocol:\nparameter with the best\nmean test accuracy"),
                  (0.745, "Leakage-free protocol:\nparameter tuned by inner\n3-fold CV on training fold")):
        box(ax, xc, yp, 0.47, hp, t)
        arrow(ax, (0.5, y_last), (xc, yp + hp / 2))
    yf = yp - hp / 2 - GAP - 0.0225
    box(ax, 0.5, yf, W, 0.045, "Accuracy, mean rank, W/T/L, Wilcoxon and Friedman tests")
    for xc in (0.255, 0.745):
        arrow(ax, (xc, yp - hp / 2), (xc, yf + 0.0225))
    ax.set_ylim(yf - 0.03, 1.005)
    save_tiff(fig, "Fig01_methodology"); return fig


def toy_data(seed=3):
    rng = np.random.RandomState(seed)
    X = np.vstack([rng.normal([0.32, 0.45], 0.11, (120, 2)), rng.normal([0.66, 0.55], 0.11, (120, 2))])
    y = np.r_[np.ones(120, int), np.full(120, 2)]
    X = (X - X.min(0)) / (X.max(0) - X.min(0))
    import gbfrs_lib as G
    yn = G.add_label_noise(y, 0.15, np.random.RandomState(seed))
    return X, y, yn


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


def fig02():
    # Methods: FigS2.tiff
    # 1. Two Gaussian classes (120 points each) in two features, scaled to [0, 1].
    # 2. 15 % of labels flipped with the label-noise routine used in all experiments.
    # 3. (a) balls from the GBFRS generator with T = 0.95; (b) balls from the MA-GBFRS-PF generator
    #    (T_hat from leave-one-out 5-NN disagreement, binomial test at alpha = 0.05).
    # 4. Circle: centre = member mean, radius = mean member distance; solid = class 1, dashed = class 2.
    import gbfrs_lib as G
    import proposed_lib as P
    X, y, yn = toy_data()
    b_t = G.generate_balls(X, yn, 0.95, np.random.RandomState(0))
    b_e = P.generate_balls_estbin(X, yn, np.random.RandomState(0))
    th = P.t_hat(X, yn)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5))
    draw_balls(axs[0], X, yn, b_t)
    axs[0].set_title(f"(a) Fixed T = 0.95: {len(b_t)} balls")
    draw_balls(axs[1], X, yn, b_e)
    axs[1].set_title(f"(b) $\\hat{{T}}$ = {th:.2f} with binomial test: {len(b_e)} balls")
    for ax in axs:
        ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
    fig.tight_layout(w_pad=1.0)
    save_tiff(fig, "FigS2_granulation"); return fig, dict(T_hat=th, n_fixed=len(b_t), n_est=len(b_e))


def fig03():
    # Methods: Fig02.tiff
    # 1. Schematic of two balls of different classes; no data are plotted.
    # 2. The centre distance d is the same in (a) and (b); only the radii change.
    # 3. Values printed are computed from the drawn geometry with p_j = 1.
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
        ax.text(1.55, -0.12, f"Margin: $\\dfrac{{d_{{st}}}}{{d_{{st}}+r_s+r_t}}$ = {m:.2f}", fontsize=8,
                va="center")
        ax.set_xlim(-0.5, 2.65); ax.set_ylim(-0.6, 0.6); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(lab)
    fig.tight_layout(w_pad=0.5)
    save_tiff(fig, "Fig02_margin"); return fig


def fig04(cells):
    # Methods: Fig03.tiff
    # 1. Mean accuracy over the 9 datasets at each noise level; each dataset value is the mean of 10 test folds.
    # 2. (a) optimistic protocol: each method's parameter set to the grid value with the best mean test accuracy
    #    per dataset and noise level; (b) leakage-free protocol: parameter tuned by inner 3-fold CV.
    # 3. Six of the 11 methods are drawn; all 11 are in Tables S1 and V.
    show = ["MA-GBFRS", "MA-GBFRS-PF", "GBFRS", "HANDI", "FAR_FIE", "All features"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, tag, ttl in zip(axs, ("opt", "lf"), ("(a) Optimistic protocol", "(b) Leakage-free protocol")):
        m = cells[tag].groupby("noise").mean()
        for meth in show:
            ax.plot(np.array(NOISE) * 100, m[meth].values * 100, label=meth, **STYLE[meth])
        ax.set_title(ttl); ax.set_xlabel("Label noise (%)"); ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
        ax.margins(x=0.04)
    axs[0].set_ylabel("Mean accuracy (%)")
    axs[1].tick_params(labelleft=True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.07), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(w_pad=1.2)
    save_tiff(fig, "Fig03_accuracy_vs_noise"); return fig


def cd_panel(ax, ranks, n, title):
    k = len(ranks)
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n))
    r = ranks.sort_values()
    lo, hi = 1, int(np.ceil(r.max()))
    ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, 1.14); ax.axis("off")
    ax.hlines(0.86, lo, hi, color="black", lw=0.8)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0.86, 0.90, color="black", lw=0.8)
        ax.text(t, 0.93, str(t), ha="center", va="bottom", fontsize=7)
    ax.hlines(1.09, lo, lo + cd, color="black", lw=1.2)
    ax.vlines([lo, lo + cd], 1.07, 1.11, color="black", lw=1.2)
    ax.text(lo + cd + 0.08, 1.09, f"CD = {cd:.2f}", ha="left", va="center", fontsize=7)
    names = list(r.index); vals = r.values
    half = int(np.ceil(k / 2))
    for i, (nm, v) in enumerate(zip(names, vals)):
        left = i < half
        yy = 0.74 - 0.105 * (i if left else (k - 1 - i))
        xt = lo - 0.25 if left else hi + 0.25
        ax.plot([v, v, xt], [0.86, yy, yy], color="black", lw=0.6)
        ax.text(xt + (-0.05 if left else 0.05), yy, f"{nm} ({v:.2f})", ha="right" if left else "left",
                va="center", fontsize=7, fontweight="bold" if nm == "MA-GBFRS" else "normal")
    # groups whose ranks differ by less than CD (maximal cliques)
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        yy = 0.83 - 0.035 * g
        ax.hlines(yy, vals[i] - 0.03, vals[j] + 0.03, color="black", lw=2.0)
    ax.set_title(title, loc="left", pad=22)
    return cd


def fig05(rk_o, rk_l, n):
    # Methods: Fig04.tiff
    # 1. Rank of each method in each of the 63 dataset x noise cells (1 = highest mean accuracy), averaged.
    # 2. Critical difference from the Nemenyi test at alpha = 0.05 (q = 3.219 for 11 methods, Demsar 2006).
    # 3. Thick bars join methods whose mean ranks differ by less than the critical difference.
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6))
    cd = cd_panel(axs[0], rk_o.mean(), n, "(a) Optimistic protocol")
    cd_panel(axs[1], rk_l.mean(), n, "(b) Leakage-free protocol")
    fig.tight_layout(h_pad=1.5)
    save_tiff(fig, "Fig04_critical_difference"); return fig, cd


def fig06(st_o, st_l):
    # Methods: FigS4.tiff
    # 1. Over the 63 dataset x noise cells, MA-GBFRS minus each method's mean accuracy.
    # 2. Win: difference > 0.5 percentage points; tie: within +-0.5 points; loss: below -0.5 points.
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    order = BASE[::-1]
    for ax, st, ttl in zip(axs, (st_o, st_l), ("(a) Optimistic protocol", "(b) Leakage-free protocol")):
        s = st.loc[order]
        yy = np.arange(len(order))
        ax.barh(yy, s.W, color="0.15", ec="black", lw=0.5, height=0.7, label="Win")
        ax.barh(yy, s["T"], left=s.W, color="0.75", ec="black", lw=0.5, height=0.7, label="Tie")
        ax.barh(yy, s.L, left=s.W + s["T"], color="white", ec="black", lw=0.5, height=0.7, label="Loss")
        for i, (w, t, l) in enumerate(zip(s.W, s["T"], s.L)):
            for start, val, col in ((0, w, "white"), (w, t, "black"), (w + t, l, "black")):
                if val >= 5:
                    ax.text(start + val / 2, i, str(val), ha="center", va="center", fontsize=7, color=col)
        ax.set_xlim(0, 63); ax.set_xticks([0, 20, 40, 63]); ax.set_title(ttl)
        ax.set_xlabel("Dataset x noise cells (n = 63)")
        ax.set_yticks(yy); ax.set_yticklabels(order)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, ["MA-GBFRS wins", "Tie", "MA-GBFRS loses"], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout(w_pad=1.0)
    save_tiff(fig, "FigS4_win_tie_loss"); return fig


def fig07(eta):
    # Methods: Fig05.tiff
    # 1. eta_hat = leave-one-out 5-NN label disagreement on each noisy training fold (repeat 0, 5 folds).
    # 2. Thin grey lines: each of the 9 datasets (mean of 5 folds); black line with circles: mean of the 9.
    # 3. x axis: actual share of changed training labels (mean of 5 folds); dashed line: eta_hat equal to it.
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    g = eta.groupby(["dataset", "noise"]).eta_hat.mean().unstack("noise")
    a = eta.groupby(["dataset", "noise"]).actual.mean().unstack("noise")
    for d in DS:
        ax.plot(a.loc[d].values * 100, g.loc[d].values * 100, color="0.65", lw=0.7)
    ax.plot(a.mean().values * 100, g.mean().values * 100, color="black", lw=1.6, marker="o", ms=3.5,
            label="Mean of 9 datasets")
    ax.plot([0, 30], [0, 30], color="black", ls="--", lw=0.8, label="Estimate = actual rate")
    ax.plot([], [], color="0.65", lw=0.7, label="Individual datasets")
    ax.set_xlabel("Actual label noise (%)"); ax.set_ylabel(r"Estimated impurity $\hat{\eta}$ (%)")
    ax.set_xticks([0, 10, 20, 30]); ax.margins(0.04)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=7)
    save_tiff(fig, "Fig05_noise_estimate"); return fig


def fig08(cells, fn):
    # Methods: FigS5.tiff
    # 1. Leakage-free protocol, 630 folds: mean accuracy over the 63 cells against mean run time per fold.
    # 2. Run time includes the inner 3-fold CV tuning of each method's parameter; marker area is proportional
    #    to the mean fraction of features kept. All features (no selection, no run time) is the dashed line.
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    f = fn[fn.method.isin(KEY2NAME)].copy(); f["method"] = f.method.map(KEY2NAME)
    from gbfrs_lib import load_dataset
    dims = {d: load_dataset(d)[0].shape[1] for d in DS}
    f["frac"] = f.nfeat / f.dataset.map(dims)
    s = f.groupby("method").agg(sec=("sec", "mean"), frac=("frac", "mean"))
    acc = cells["lf"].mean()
    # label offsets in points (dx, dy) and alignment, set by hand so that no two labels collide
    offs = {"MA-GBFRS": (14, 8, "left"), "FAR_FIE": (14, -9, "left"), "HANDI": (8, -10, "left"),
            "FRDMAR": (10, -11, "left"), "MA-GBFRS-PF": (0, -11, "center"), "FS_NDEM": (-7, 0, "right"),
            "GBFRS": (7, 4, "left"), "FNRS": (0, -10, "center"), "GBFRS (code)": (7, 0, "left"),
            "FRFS": (7, 0, "left")}
    for m in BASE + ["MA-GBFRS"]:
        if m == "All features":
            continue
        x0, y0 = s.loc[m, "sec"], acc[m] * 100
        ax.scatter(x0, y0, s=10 + 40 * s.loc[m, "frac"], c="black" if m.startswith("MA-GBFRS") else "0.6",
                   ec="black", lw=0.5, zorder=3)
        dx, dy, ha = offs[m]
        lead = dict(arrowprops=dict(arrowstyle="-", lw=0.5, color="black", shrinkA=0, shrinkB=3)) \
            if m in ("MA-GBFRS", "FAR_FIE") else {}
        ax.annotate(m, (x0, y0), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, va="center",
                    fontweight="bold" if m == "MA-GBFRS" else "normal", **lead)
    ax.axhline(acc["All features"] * 100, color="black", ls="--", lw=0.7)
    ax.text(0.045, acc["All features"] * 100 + 0.3, "All features", fontsize=7, va="bottom")
    ax.set_xscale("log"); ax.set_xlim(0.04, 6)
    ax.set_xticks([0.05, 0.1, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.5", "1", "2"])
    ax.set_xlabel("Run time per fold (s, log scale)"); ax.set_ylabel("Mean accuracy (%)")
    ax.margins(y=0.06)
    save_tiff(fig, "FigS5_accuracy_vs_time"); return fig, s


def figS1(paths):
    # Methods: FigS1.tiff
    # 1. One illustrative fold (repeat 0, fold 0, 20 % label noise) of the dataset with the largest gap between
    #    the first-stop and full-path prefix sizes; balls from the purity threshold T picked for MA-GBFRS.
    # 2. Dependency (ratio measure) after each greedy step; open marker: where the first-stop rule ends,
    #    filled marker: the maximum over the full path (change S).
    d = max(paths, key=lambda k: abs(paths[k]["best"] - paths[k]["first"]))
    p = paths[d]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(1, len(p["path"]) + 1)
    ax.plot(x, p["path"], color="black", lw=1.0, marker=".", ms=3)
    ax.plot(p["first"], p["path"][p["first"] - 1], "o", mfc="white", mec="black", ms=6, label=f"First stop ({p['first']} features)")
    ax.plot(p["best"], p["path"][p["best"] - 1], "o", color="black", ms=6, label=f"Full-path maximum ({p['best']} features)")
    ax.set_xlabel("Number of features selected"); ax.set_ylabel("Dependency")
    ax.set_title(f"{DS_LABEL[d]}, 20 % label noise"); ax.legend(loc="lower right", fontsize=7); ax.margins(0.04)
    save_tiff(fig, "FigS1_dependency_path"); return fig, d


def figS2(op):
    # Methods: FigS6.tiff
    # 1. Optimistic-protocol rows: test accuracy at each purity threshold T, averaged over 630 folds
    #    (9 datasets x 7 noise levels x 10 folds) for the three methods that need T.
    # 2. MA-GBFRS-PF needs no T and is drawn as a horizontal line at its mean accuracy.
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    sty = {"MS_tunedT": ("MA-GBFRS", STYLE["MA-GBFRS"]), "GBFRS": ("GBFRS", STYLE["GBFRS"]),
           "GBFRS_code": ("GBFRS (code)", dict(color="0.6", ls=":", marker="v", ms=3.5, lw=1.0))}
    for k, (lab, st) in sty.items():
        s = op[op.method == k].copy(); s["T"] = s.param.astype(float)
        m = s.groupby("T").acc.mean()
        ax.plot(m.index, m.values * 100, label=lab, **st)
    pf = op[op.method == "Proposed"].acc.mean()   # run key of MA-GBFRS-PF
    ax.axhline(pf * 100, color="black", ls="--", lw=0.8, label="MA-GBFRS-PF (no T)")
    ax.set_xlabel("Purity threshold T"); ax.set_ylabel("Mean accuracy (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7); ax.margins(0.04)
    save_tiff(fig, "FigS6_T_sensitivity"); return fig


def figS3():
    # Methods: FigS3.tiff
    # 1. Development folds (repeated stratified 5-fold, 2 repeats, seed 2026), leakage-free protocol.
    # 2. Mean accuracy over 63 dataset x noise cells of the 8 combinations of G (T or significance-test
    #    splitting), M (paper or ratio measure) and S (first stop or full path), and of all features.
    ab = pd.read_csv(os.path.join(RES, "protoB_ablation_folds.csv"))
    c = ab.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")
    m = c.mean().sort_values()
    lab = {k: k.replace("GT_", "T, ").replace("Gsig_", "sig, ").replace("Mpaper_", "paper, ")
           .replace("Mratio_", "ratio, ").replace("Sfirst", "first").replace("Spath", "path") for k in m.index}
    lab["ALL"] = "All features"; lab["GT_Mpaper_Sfirst"] += " (GBFRS)"
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    yy = np.arange(len(m))
    for i, k in enumerate(m.index):
        ax.plot(m[k] * 100, i, "o", ms=5, color="black" if k == "GT_Mratio_Spath" else "white", mec="black",
                mew=0.8, zorder=3)
        ax.text(m[k] * 100 + 0.18, i, f"{m[k] * 100:.2f}", va="center", fontsize=7)
    ax.set_yticks(yy); ax.set_yticklabels([lab[k] for k in m.index])
    ax.grid(axis="y", color="0.85", lw=0.5)
    ax.set_xlim(72.5, 78.3); ax.set_xlabel("Mean accuracy (%)")
    ax.set_title("G, M, S", fontsize=7, loc="left", x=-0.42)
    save_tiff(fig, "FigS3_ablation"); return fig, c


# ============================================================================ tables
def pct(v, nd=2):
    return f"{v * 100:.{nd}f}"


def fmt_p(p):
    return "-" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def build_tables(cells, so, sl, chi_o, pf_o, chi_l, pf_l, published, fn, eta):
    import gbfrs_lib as G
    T = {}
    # ---- Table I: datasets
    rows = []
    for d in DS:
        X, y = G.load_dataset(d)
        rows.append([DS_LABEL[d], X.shape[0], X.shape[1], len(np.unique(y))])
    T["I"] = ("Datasets", pd.DataFrame(rows, columns=["Dataset", "Samples", "Features", "Classes"]))
    # ---- Table II: methods and parameter grids
    import baselines_lib as BL
    rows = [["FAR_FIE", REF["FAR_FIE"], "Similarity width w", "0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0"],
            ["FRFS", REF["FRFS"], "None", "-"],
            ["FS_NDEM", REF["FS_NDEM"], "Neighbourhood radius δ", "0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30, 0.40"],
            ["FRDMAR", REF["FRDMAR"], "None", "-"],
            ["FNRS", REF["FNRS"], "λ × α", "{0.1, 0.3, 0.5} x {0.5, 0.75, 1.0}"],
            ["HANDI", REF["HANDI"], "Neighbourhood radius δ", "0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50"],
            ["GBFRS", REF["GBFRS"], "Purity threshold T", "0.60 to 0.95, step 0.05"],
            ["GBFRS (code)", REF["GBFRS (code)"], "Purity threshold T", "0.60 to 0.95, step 0.05"],
            ["MA-GBFRS", "This work", "Purity threshold T", "0.60 to 0.95, step 0.05"],
            ["MA-GBFRS-PF", "This work", "None (T estimated)", "-"]]
    # cross-check the grids against baselines_lib
    assert [d["w"] for d in BL.BASELINES["FAR_FIE"][1]] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    assert [d["delta"] for d in BL.BASELINES["FS_NDEM"][1]] == [0.04, 0.06, 0.08, 0.1, 0.14, 0.2, 0.3, 0.4]
    assert [d["delta"] for d in BL.BASELINES["HANDI"][1]] == [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    assert len(BL.BASELINES["FNRS"][1]) == 9
    T["II"] = ("Compared methods and parameter grids",
               pd.DataFrame(rows, columns=["Method", "Source", "Parameter", "Grid"]))
    # ---- Table III: reproduction of GBFRS (authors' protocol, clean test labels)
    r1 = pd.read_csv(os.path.join(RES, "Table_R1_reproduction_vs_paper.csv"))
    rows = []
    for d in DS:
        s = r1[r1.dataset == d]; z = s[s.noise == 0].iloc[0]
        rows.append([DS_LABEL[d], pct(z.paper), pct(z.GBFRS_code_Atext), pct(z.GBFRS_paper_Atext),
                     pct(s.paper.mean()), pct(s.GBFRS_code_Atext.mean()), pct(s.GBFRS_paper_Atext.mean())])
    rows.append(["Average", pct(r1[r1.noise == 0].paper.mean()), pct(r1[r1.noise == 0].GBFRS_code_Atext.mean()),
                 pct(r1[r1.noise == 0].GBFRS_paper_Atext.mean()), pct(r1.paper.mean()),
                 pct(r1.GBFRS_code_Atext.mean()), pct(r1.GBFRS_paper_Atext.mean())])
    T["III"] = ("Reproduction of GBFRS under the authors' protocol, accuracy (%)",
                pd.DataFrame(rows, columns=["Dataset", "0 %: Published", "0 %: Released code", "0 %: As printed",
                                            "0-30 %: Published", "0-30 %: Released code", "0-30 %: As printed"]))
    # ---- Table IV: ablation
    ab = pd.read_csv(os.path.join(RES, "protoB_ablation_folds.csv"))
    ca = ab.groupby(["dataset", "noise", "method"]).acc.mean().unstack("method")
    rows = []
    for k, g, m, s in (("GT_Mpaper_Sfirst", "T", "Paper", "First stop"), ("GT_Mpaper_Spath", "T", "Paper", "Full path"),
                       ("GT_Mratio_Sfirst", "T", "Ratio", "First stop"), ("GT_Mratio_Spath", "T", "Ratio", "Full path")):
        p = wilcoxon(ca[k], ca["GT_Mpaper_Sfirst"]).pvalue if k != "GT_Mpaper_Sfirst" else np.nan
        rows.append(["(a) Development folds", g, m, s, pct(ca[k].mean()), "-", fmt_p(p), "-"])
    fo, fl = cells["opt"], cells["lf"]
    for nm, g in (("GBFRS", "T"), ("MA-GBFRS", "T"), ("MA-GBFRS-PF", "T̂, binomial test")):
        po = wilcoxon(fo[nm], fo["GBFRS"]).pvalue if nm != "GBFRS" else np.nan
        pl = wilcoxon(fl[nm], fl["GBFRS"]).pvalue if nm != "GBFRS" else np.nan
        mm, ss = ("Paper", "First stop") if nm == "GBFRS" else ("Ratio", "Full path")
        rows.append(["(b) Confirmation folds", g, mm, ss, pct(fl[nm].mean()), pct(fo[nm].mean()), fmt_p(pl), fmt_p(po)])
    lf2 = cells["fn"]; op2 = cells["op_all"]
    for k, g in (("Gest", "T̂, purity split"), ("Gsigov", "Significance test, overlap splitting")):
        a = lf2[lf2.method == k].groupby(["dataset", "noise"]).acc.mean()
        b = op2[op2.method == k].groupby(["dataset", "noise"]).acc.mean()
        pl = wilcoxon(a.values, fl["GBFRS"].loc[a.index].values).pvalue
        po = wilcoxon(b.values, fo["GBFRS"].loc[b.index].values).pvalue
        rows.append(["(b) Confirmation folds", g, "Ratio", "Full path", pct(a.mean()), pct(b.mean()), fmt_p(pl), fmt_p(po)])
    T["IV"] = ("Ablation of the three changes, mean accuracy (%) over 63 dataset x noise cells",
               pd.DataFrame(rows, columns=["Fold set", "G", "M", "S", "Leakage-free", "Optimistic",
                                           "p vs GBFRS (LF)", "p vs GBFRS (Opt)"]))
    # ---- Table V: per-dataset accuracy, averaged over the 7 noise levels
    blocks = []
    for tag, lab in (("opt", "Optimistic"), ("lf", "Leakage-free")):
        c = cells[tag]
        per = c.groupby("dataset").mean().reindex(DS)
        rk = c.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1).mean()
        t = per * 100
        t.index = [DS_LABEL[d] for d in DS]
        t.loc["Average"] = c.mean() * 100
        t.loc["Mean rank"] = rk
        t = t.apply(lambda col: col.map(lambda v: f"{v:.2f}"))
        t.insert(0, "Protocol", lab)
        blocks.append(t)
    T["V"] = ("Accuracy (%) per dataset, averaged over the seven noise levels",
              pd.concat(blocks).reset_index().rename(columns={"index": "Dataset"}))
    # ---- Table VI: overall statistics, both protocols
    rows = []
    for m in ORDER:
        rows.append([m, pct(so.loc[m, "mean_acc"]), f"{so.loc[m, 'mean_rank']:.2f}",
                     "-" if m == "MA-GBFRS" else f"{so.loc[m, 'W']}/{so.loc[m, 'T']}/{so.loc[m, 'L']}",
                     fmt_p(so.loc[m, "p"]),
                     pct(sl.loc[m, "mean_acc"]), f"{sl.loc[m, 'mean_rank']:.2f}",
                     "-" if m == "MA-GBFRS" else f"{sl.loc[m, 'W']}/{sl.loc[m, 'T']}/{sl.loc[m, 'L']}",
                     fmt_p(sl.loc[m, "p"])])
    T["VI"] = ("Mean accuracy, mean rank and pairwise tests against MA-GBFRS over 63 cells",
               pd.DataFrame(rows, columns=["Method", "Opt: Acc (%)", "Opt: Rank", "Opt: W/T/L", "Opt: p",
                                           "LF: Acc (%)", "LF: Rank", "LF: W/T/L", "LF: p"]))
    T["VI_note"] = (f"Friedman test, optimistic: chi2 = {chi_o:.1f}, p = {pf_o:.1e}; "
                    f"leakage-free: chi2 = {chi_l:.1f}, p = {pf_l:.1e}. W/T/L: MA-GBFRS wins, ties (within 0.5 "
                    "points) or loses; p: Wilcoxon signed-rank test.")
    # ---- Table VII: subset size and run time (leakage-free)
    f = fn[fn.method.isin(KEY2NAME)].copy(); f["method"] = f.method.map(KEY2NAME)
    dims = {d: G.load_dataset(d)[0].shape[1] for d in DS}
    f["frac"] = f.nfeat / f.dataset.map(dims)
    s = f.groupby("method").agg(nfeat=("nfeat", "mean"), frac=("frac", "mean"), sec=("sec", "mean")).reindex(ORDER)
    T["VII"] = ("Selected features and run time per fold (leakage-free protocol)",
                pd.DataFrame({"Method": ORDER, "Features kept": [f"{v:.2f}" for v in s.nfeat],
                              "Fraction kept (%)": [f"{v * 100:.1f}" for v in s.frac],
                              "Time per fold (s)": ["-" if m == "All features" else f"{v:.3f}" for m, v in zip(ORDER, s.sec)]}))
    # ---- Table VIII: published accuracies (GBFRS paper, Table II) against ours, by noise level
    pub = published.groupby(["method", "noise"]).acc.mean().unstack("noise")
    rows = []
    for m in ["FAR_FIE", "FS_NDEM", "FRDMAR", "FNRS", "HANDI", "GBFRS"]:
        rows.append([m, REF[m], "Published [GBFRS, Table II]"] + [pct(v) for v in pub.loc[m].values] + [pct(pub.loc[m].mean())])
    for tag, lab in (("opt", "Optimistic"), ("lf", "Leakage-free")):
        g = cells[tag].groupby("noise").mean()
        for m in ("MA-GBFRS", "MA-GBFRS-PF"):
            rows.append([m, "This work", lab] + [pct(v) for v in g[m].values] + [pct(g[m].mean())])
    T["VIII"] = ("Comparison with published results on the same nine datasets, mean accuracy (%)",
                 pd.DataFrame(rows, columns=["Method", "Source", "Protocol"] + [f"{int(n * 100)} %" for n in NOISE] + ["Mean"]))
    # ---- supplementary: per-noise per-dataset mean +- sd, both protocols
    S = {}
    for tag, lab in (("opt", "optimistic"), ("lf", "leakage-free")):
        df = cells[tag + "_folds"]
        g = df.groupby(["noise", "dataset", "method"]).acc
        mean, sd = g.mean().unstack("method")[ORDER], g.std().unstack("method")[ORDER]
        for nz in NOISE:
            t = (mean.loc[nz].reindex(DS) * 100).round(2).astype(str) + " ± " + (sd.loc[nz].reindex(DS) * 100).round(2).astype(str)
            t.index = [DS_LABEL[d] for d in DS]
            S[f"{lab}_{int(nz * 100):02d}"] = (f"Accuracy (%) at {int(nz * 100)} % label noise, {lab} protocol (mean ± SD over 10 folds)",
                                               t.reset_index().rename(columns={"index": "Dataset"}))
    return T, S


def write_docx(tables, path, numerals, prefix="TABLE", notes=None):
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_ORIENT
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(8)
    for key, num in numerals:
        title, df = tables[key]
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{prefix} {num}"); r.font.size = Pt(8)
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(title.upper() if prefix == "TABLE" else title); r.font.size = Pt(8)
        t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
        for j, c in enumerate(df.columns):
            t.rows[0].cells[j].text = str(c)
            for rr in t.rows[0].cells[j].paragraphs[0].runs:
                rr.font.bold = True; rr.font.size = Pt(8)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for j, v in enumerate(row.values):
                cells[j].text = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
                for rr in cells[j].paragraphs[0].runs:
                    rr.font.size = Pt(8)
        if notes and key in notes:
            p = doc.add_paragraph(); r = p.add_run(notes[key]); r.font.size = Pt(7)
        doc.add_paragraph()
    doc.save(path)


CAPTIONS = [
    ("Fig. 1", "Fig01_methodology", "Overall methodology of the study."),
    ("Fig. 2", "Fig02_margin", "Lower approximation of GBFRS and the radius-purity margin."),
    ("TABLE I", "Table_I", "Datasets."),
    ("TABLE II", "Table_II", "Compared methods and parameter grids."),
    ("TABLE III", "Table_III", "Reproduction of GBFRS."),
    ("TABLE IV", "Table_IV", "Ablation study."),
    ("Fig. 3", "Fig03_accuracy_vs_noise", "Mean accuracy against label noise."),
    ("TABLE V", "Table_V", "Mean accuracy, mean rank and pairwise tests."),
    ("Fig. 4", "Fig04_critical_difference", "Critical-difference diagrams."),
    ("Fig. 5", "Fig05_noise_estimate", "Estimated impurity against actual label noise."),
    ("TABLE VI", "Table_VI", "Comparison with published results."),
    ("Fig. S1", "FigS1_dependency_path", "Dependency along the greedy path."),
    ("Fig. S2", "FigS2_granulation", "Granular balls on a toy set with 15 % label noise."),
    ("Fig. S3", "FigS3_ablation", "Development-fold ablation."),
    ("TABLE S1", "Table_S1", "Accuracy per dataset averaged over noise levels."),
    ("Fig. S4", "FigS4_win_tie_loss", "Wins, ties and losses of MA-GBFRS."),
    ("TABLE S2", "Table_S2", "Selected features and run time."),
    ("Fig. S5", "FigS5_accuracy_vs_time", "Accuracy against run time."),
    ("Fig. S6", "FigS6_T_sensitivity", "Accuracy against the purity threshold T."),
]


def main(paper_txt=None):
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    pub_csv = os.path.join(ROOT, "data", "gbfrs_published_table2.csv")
    if paper_txt:
        parse_published(paper_txt).to_csv(pub_csv, index=False)
    published = pd.read_csv(pub_csv)
    cells = load_cells()
    so, rk_o, chi_o, pf_o = stats(cells["opt"])
    sl, rk_l, chi_l, pf_l = stats(cells["lf"])
    eta = check_eta(); eta.to_csv(os.path.join(OUT, "data", "check_eta_hat.csv"), index=False)
    paths = check_paths()
    pd.DataFrame([dict(dataset=d, T=v["T"], first_stop=v["first"], path_max=v["best"], n_features=len(v["path"]))
                  for d, v in paths.items()]).to_csv(os.path.join(OUT, "data", "check_dependency_path.csv"), index=False)
    figs = {}
    figs["Fig01"] = fig01()
    figs["Fig02"], toy = fig02()
    figs["Fig03"] = fig03()
    figs["Fig04"] = fig04(cells)
    figs["Fig05"], cd = fig05(rk_o, rk_l, len(cells["opt"]))
    figs["Fig06"] = fig06(so, sl)
    figs["Fig07"] = fig07(eta)
    figs["Fig08"], cost = fig08(cells, cells["fn"])
    figs["FigS1"], s1d = figS1(paths)
    figs["FigS2"] = figS2(cells["op_all"])
    figs["FigS3"], _ = figS3()
    T, S = build_tables(cells, so, sl, chi_o, pf_o, chi_l, pf_l, published, cells["fn"], eta)
    NEW = {"I": "I", "II": "II", "III": "III", "IV": "IV", "VI": "V", "VIII": "VI", "V": "S1", "VII": "S2"}
    for k, n in NEW.items():
        T[k][1].to_csv(os.path.join(OUT, f"Table_{n}.csv"), index=False)
    for k, (_, df) in S.items():
        df.to_csv(os.path.join(OUT, "data", f"Supp_{k}.csv"), index=False)
    write_docx(T, os.path.join(OUT, "Tables_I-VI.docx"),
               [(k, NEW[k]) for k in ("I", "II", "III", "IV", "VI", "VIII")], notes={"VI": T["VI_note"]})
    S2 = {"V": T["V"], "VII": T["VII"], **S}
    write_docx(S2, os.path.join(OUT, "Supp_Tables.docx"),
               [(k, f"S{i + 1}") for i, k in enumerate(S2)], prefix="Table")
    with open(os.path.join(OUT, "captions.txt"), "w") as fh:
        for lab, f, cap in CAPTIONS:
            fh.write(f"{lab}. {cap}    [{f}]\n")
    so.to_csv(os.path.join(OUT, "data", "stats_optimistic.csv")); sl.to_csv(os.path.join(OUT, "data", "stats_leakfree.csv"))
    info = dict(friedman_opt=(chi_o, pf_o), friedman_lf=(chi_l, pf_l), nemenyi_cd=cd, toy=toy, figS1_dataset=s1d)
    json.dump(info, open(os.path.join(OUT, "data", "info.json"), "w"), indent=1, default=float)
    return dict(cells=cells, so=so, sl=sl, T=T, S=S, figs=figs, eta=eta, paths=paths, info=info, cost=cost,
                published=published)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
    print("assets written to", OUT)
