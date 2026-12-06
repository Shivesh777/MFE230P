"""Aggregate every experiment into the paper's tables (CSV + LaTeX) and figures (PDF)."""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btcml.stats import boot
from btcml.models import SPECS
from btcml.data import load_dataset

OUT = "paper_out"; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "axes.grid": True, "axes.axisbelow": True, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02, "lines.linewidth": 1.6})
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#7a7a7a"
FAMILY = {m: v[0] for m, v in SPECS.items()}
BASE = {"Majority (always up)": "Baseline", "Momentum (24h return)": "Baseline", "AR(p) Box-Jenkins": "Baseline",
        "Kalman local trend": "Baseline", "k-means regimes": "Instance", "GRU (48h seq)": "Neural net"}
FAMILY.update(BASE)
FAM_ORDER = ["Linear", "Generative", "Instance", "SVM", "Tree", "Bagging", "Boosting", "Neural net"]
FCOL = dict(zip(FAM_ORDER, PAL)); FCOL["Baseline"] = GRAY
REF = "Logit L2 (ridge)"
W1, W2 = 3.35, 6.9  # one / two column widths (in)


def fname(m):
    return m.replace(" ", "_").replace("(", "").replace(")", "")


def load(tag):
    P, D = [], []
    for p in glob.glob(f"results/{tag}/*_pred.parquet"):
        P.append(pd.read_parquet(p))
        D.append(pd.read_csv(p.replace("_pred.parquet", "_diag.csv")))
    if not P:
        return None, None
    return pd.concat(P, ignore_index=True), pd.concat(D, ignore_index=True)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png", dpi=200); plt.close(fig)


def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


summary = {}
# ------------------------------------------------------------------ main tables
res = {}
for tag in ["dev_FX", "oos_FX"]:
    P, D = load(tag)
    if P is None:
        continue
    ml = [m for m in P.model.unique() if m in SPECS]
    if len(ml) > 5:  # equal-weight average of all tuned ML models' probabilities
        E = P[P.model.isin(ml)].groupby(["timestamp_utc", "row", "y", "fwd_ret"], as_index=False).agg(p=("p", "mean"), fold=("fold", "first"))
        E["model"] = "Ensemble (mean of ML models)"
        P = pd.concat([P, E[P.columns]], ignore_index=True)
        FAMILY["Ensemble (mean of ML models)"] = "Baseline"
    models = sorted(P.model.unique())
    b = boot(P, models, ref=REF, B=500)
    for c in ["train_auc", "val_auc"]:
        if c not in D:
            D[c] = np.nan
    hl = D.model.isin(["Linear SVM", "RBF SVM"]) & (D.train_auc < 0.5)
    D.loc[hl, "train_auc"] = 1 - D.loc[hl, "train_auc"]  # Platt sign flip: report ranking strength of the raw score
    g = D.groupby("model")
    b = b.merge(g[["train_auc", "val_auc", "test_auc"]].mean().rename(columns=lambda c: "fold_" + c), left_on="model", right_index=True, how="left")
    b["fold_win"] = b.model.map(D.assign(w=D.test_auc > 0.5).groupby("model").w.mean())
    b["family"] = b.model.map(FAMILY)
    b["up_pred"] = b.model.map(P.groupby("model").p.apply(lambda s: (s > 0.5).mean()))
    res[tag] = (P, D, b)
    b.to_csv(f"{TAB}/{tag}_summary.csv", index=False)

if "dev_FX" in res:
    bd = res["dev_FX"][2].set_index("model")
    bo = res["oos_FX"][2].set_index("model") if "oos_FX" in res else None
    order = list(bd.sort_values("auc", ascending=False).index)
    fam_rank = {f: i for i, f in enumerate(["Baseline"] + FAM_ORDER)}
    order = sorted(order, key=lambda m: (fam_rank[FAMILY[m]], -bd.loc[m, "auc"]))
    lines = []
    for m in order:
        r = bd.loc[m]
        o = bo.loc[m] if bo is not None and m in bo.index else None
        gap = r.fold_train_auc - r.fold_test_auc if not np.isnan(r.fold_train_auc) else np.nan
        cells = [m, f"{r.auc:.3f}", f"[{r.auc_lo:.3f}, {r.auc_hi:.3f}]", f"{100*r.acc:.1f}", f"{r.logloss:.3f}",
                 fmt(gap, 2), fmt(r.fold_test_auc), ""]
        if o is not None:
            cells += [f"{o.auc:.3f}", f"[{o.auc_lo:.3f}, {o.auc_hi:.3f}]", f"{100*o.acc:.1f}", f"{o.logloss:.3f}", fmt(o.fold_test_auc)]
        else:
            cells += ["--"] * 5
        lines.append((FAMILY[m], " & ".join(cells) + r" \\"))
    body, last = [], None
    for fam, l in lines:
        if last is not None and fam != last:
            body.append(r"\addlinespace[2pt]")
        body.append(l); last = fam
    open(f"{TAB}/main_results.tex", "w").write("\n".join(body) + "\n\\bottomrule\n")

# ------------------------------------------------------------------ Fig: data
f = load_dataset("binance")
fig, ax = plt.subplots(2, 1, figsize=(W2, 2.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.08))
ax[0].plot(f.timestamp_utc, f.close, color=PAL[0], lw=0.8)
ax[0].set_yscale("log"); ax[0].set_ylabel("BTCUSDT close (log)")
for a in ax:
    a.axvspan(pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2022-12-01", tz="UTC"), color="#e8f0fb", zorder=0, lw=0)
    a.axvspan(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2026-12-05", tz="UTC"), color="#fdeee5", zorder=0, lw=0)
ax[0].text(pd.Timestamp("2019-02-01", tz="UTC"), 1.2e5, "development: 16 test quarters", fontsize=7.5, color="#333")
ax[0].text(pd.Timestamp("2023-02-01", tz="UTC"), 1.2e5, "final out-of-sample: 16 test quarters", fontsize=7.5, color="#333")
ax[0].set_ylim(2.5e3, 2.2e5)
q = f.dropna(subset=["y"]).set_index("timestamp_utc").y.resample("QS").mean()
ax[1].bar(q.index, q.values - 0.5, width=80, bottom=0.5, color=[PAL[5] if v > .5 else PAL[7] for v in q.values], lw=0)
ax[1].axhline(0.5, color="#444", lw=0.6)
ax[1].set_ylabel("share up\n(next 24h)"); ax[1].set_ylim(0.38, 0.68)
save(fig, "fig_data")

# ------------------------------------------------------------------ Fig: model AUC with CIs
if "dev_FX" in res:
    fig, axs = plt.subplots(1, 2, figsize=(W2, 4.1), sharey=True, gridspec_kw=dict(wspace=0.06))
    ylab = order[::-1]
    for a, tag, title in [(axs[0], "dev_FX", "Development 2019–2022"), (axs[1], "oos_FX", "Final out-of-sample 2023–2026")]:
        if tag not in res:
            a.set_visible(False); continue
        b = res[tag][2].set_index("model")
        for i, m in enumerate(ylab):
            if m not in b.index:
                continue
            r = b.loc[m]
            c = FCOL[FAMILY[m]]
            a.plot([r.auc_lo, r.auc_hi], [i, i], color=c, lw=1.4, solid_capstyle="round")
            a.plot(r.auc, i, "o", ms=4.5, color=c, mec="white", mew=0.8)
        a.axvline(0.5, color="#333", lw=0.7)
        if REF in b.index:
            a.axvline(b.loc[REF, "auc"], color=FCOL["Linear"], lw=0.7, ls=(0, (3, 2)))
        a.set_title(title)
        a.set_xlim(0.45, 0.575); a.set_xticks([0.46, 0.48, 0.50, 0.52, 0.54, 0.56]); a.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(ylab))); axs[0].set_yticklabels(ylab)
    fig.supxlabel("pooled test AUC with 95% week-block bootstrap interval (dashed: ridge logit; solid: no skill)", y=0.035, fontsize=8)
    handles = [Line2D([], [], marker="o", ls="", color=FCOL[k], label=k) for k in ["Baseline"] + FAM_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, bbox_to_anchor=(0.55, -0.025), handletextpad=0.1, columnspacing=0.8)
    save(fig, "fig_models")

    # -------------------------------------------------------------- Fig: overfitting diagnostics
    D = res["dev_FX"][1]
    g = D.groupby("model")[["train_auc", "val_auc", "test_auc"]].mean().dropna()
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(wspace=0.3))
    for a, x, xl in [(axs[0], "train_auc", "in-sample (train) AUC"), (axs[1], "val_auc", "validation AUC of the selected setting")]:
        for m, r in g.iterrows():
            a.plot(r[x], r.test_auc, "o", ms=5, color=FCOL[FAMILY[m]], mec="white", mew=0.7)
        lo = min(g[x].min(), g.test_auc.min()) - 0.01
        hi = max(g[x].max(), g.test_auc.max()) + 0.01
        a.plot([0.5, 0.6], [0.5, 0.6], color="#999", lw=0.6, ls=(0, (2, 2)))
        a.set_xlabel(xl); a.set_ylabel("test AUC (mean over folds)")
        a.set_ylim(0.47, 0.57)
    lab = {"XGBoost": "XGBoost", "Extra trees": "Extra trees", "Logit L2 (ridge)": "Ridge",
           "Decision tree": "Tree", "kNN": "kNN", "MLP 5x": "MLP 5x", "Random forest": "RF", "Momentum (24h return)": "Momentum"}
    for a, x in [(axs[0], "train_auc"), (axs[1], "val_auc")]:
        for m, t in lab.items():
            if m in g.index:
                a.annotate(t, (g.loc[m, x], g.loc[m, "test_auc"]), xytext=(3, 2), textcoords="offset points", fontsize=6.5, color="#333")
    axs[0].set_title("(a) Train–test gap: variance"); axs[1].set_title("(b) Validation optimism: selection noise")
    fig.legend(handles=handles, loc="lower center", ncol=9, frameon=False, bbox_to_anchor=(0.5, -0.14), handletextpad=0.1, columnspacing=0.8)
    axs[0].text(0.505, 0.555, "train = test", fontsize=6.5, color="#777", rotation=0)
    save(fig, "fig_overfit")

    # -------------------------------------------------------------- Fig: per-fold heatmap
    DD = pd.concat([res[t][1] for t in res])
    piv = DD.pivot_table(index="model", columns="test_start", values="test_auc").reindex(order).dropna(how="all")
    fig, a = plt.subplots(figsize=(W2, 4.0))
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("div", ["#c43c3d", "#f3b9b0", "#f2f2f2", "#a9c8ef", "#1f63b5"])
    im = a.imshow(piv.values, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0.5, 0.40, 0.60))
    a.set_yticks(range(len(piv))); a.set_yticklabels(piv.index)
    a.set_xticks(range(piv.shape[1])); a.set_xticklabels([f"{c[2:4]}Q{(int(c[5:7])-1)//3+1}" for c in piv.columns], rotation=90, fontsize=6.5)
    a.grid(False)
    nd = sum(c < "2023" for c in piv.columns)
    a.axvline(nd - 0.5, color="#222", lw=1.2)
    a.text(nd / 2, -0.9, "development", ha="center", fontsize=7.5); a.text(nd + (piv.shape[1] - nd) / 2, -0.9, "final out-of-sample", ha="center", fontsize=7.5)
    for s in a.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.01); cb.set_label("test AUC"); cb.outline.set_visible(False)
    save(fig, "fig_folds")
    summary["fold_corr_mean"] = float(piv.T.corr().values[np.triu_indices(len(piv), 1)].mean())

# ------------------------------------------------------------------ Fig: complexity curves
comp = [p for p in glob.glob("results/complexity/*.csv")]
if comp:
    C = pd.concat([pd.read_csv(p) for p in comp])
    panels = [("Logit L2 (ridge)", "C", "Ridge logit: $C=1/\\lambda$", True),
              ("kNN", "k", "kNN: $k$ (reversed)", True),
              ("Decision tree", "max_depth", "Tree: max depth", False),
              ("Random forest", "min_samples_leaf", "RF: min leaf (reversed)", True),
              ("XGBoost depth 2", "rounds", "XGBoost depth 2: rounds", True),
              ("XGBoost depth 6", "rounds", "XGBoost depth 6: rounds", True),
              ("RBF SVM", "gamma", "RBF SVM: $\\gamma$", True),
              ("MLP 1x", "width", "MLP, 1 layer: width", True)]
    panels = [p for p in panels if p[0] in set(C.model)]
    fig, axs = plt.subplots(2, 4, figsize=(W2, 3.7), gridspec_kw=dict(wspace=0.38, hspace=0.62))
    for a, (m, pn, title, logx) in zip(axs.ravel(), panels):
        d = C[C.model == m].groupby(["value", "split"]).auc.mean().unstack()
        x = d.index.values.astype(float)
        if pn in ("k", "min_samples_leaf"):
            a.invert_xaxis()
        for s, col, ls in [("train", "#9a9a9a", "-"), ("val", PAL[1], "-"), ("test", PAL[0], "-")]:
            a.plot(x, d[s], color=col, ls=ls, marker="o", ms=2.5, lw=1.3, label=s)
        if logx:
            a.set_xscale("log")
        a.set_title(title, fontsize=7.8)
        a.set_ylim(0.48, max(0.62, min(1.0, d["train"].max() + 0.02)))
        a.axhline(0.5, color="#333", lw=0.5)
    for a in axs.ravel()[len(panels):]:
        a.set_visible(False)
    axs[0, 0].set_ylabel("AUC"); axs[1, 0].set_ylabel("AUC")
    axs[0, 0].legend(frameon=False, loc="upper left", fontsize=6.8)
    save(fig, "fig_complexity")
    # numbers for text
    for m in set(C.model):
        d = C[C.model == m].groupby(["value", "split"]).auc.mean().unstack()
        summary[f"cx_{m}"] = dict(best_val=float(d.val.idxmax()), best_test=float(d.test.idxmax()),
                                  test_at_best_val=float(d.test.loc[d.val.idxmax()]), max_train=float(d.train.max()))

# ------------------------------------------------------------------ Learning curve (window length)
lc = {}
for days in [90, 180, 365, 730, 1460]:
    tag = "dev_FX" if days == 365 else f"lc_{days}"
    P, D = load(tag)
    if P is None:
        continue
    P = P[P.fold.isin([10, 11, 12, 13, 14, 15])]
    for m, g in P.groupby("model"):
        from sklearn.metrics import roc_auc_score
        lc[(m, days)] = roc_auc_score(g.y, g.p)
if lc:
    L = pd.Series(lc).unstack()
    L = L.loc[[m for m in ["Logit L2 (ridge)", "Random forest", "XGBoost", "CatBoost", "MLP 1x", "kNN"] if m in L.index]]
    L = L[[c for c in [90, 180, 365, 730, 1460] if c in L.columns]]
    L.to_csv(f"{TAB}/learning_curve.csv")
    fig, a = plt.subplots(figsize=(W1 * 1.25, 2.0))
    for m in L.index:
        a.plot(L.columns, L.loc[m], marker="o", ms=3, color=FCOL[FAMILY[m]], label=m,
               ls="-" if FAMILY[m] != "Boosting" or m == "XGBoost" else (0, (3, 1.5)))
    a.set_xscale("log"); a.set_xticks(L.columns); a.set_xticklabels([f"{c//30 if c < 365 else c//365}{'m' if c < 365 else 'y'}" for c in L.columns])
    a.minorticks_off()
    a.axhline(0.5, color="#333", lw=0.5)
    a.set_xlabel("rolling training window"); a.set_ylabel("pooled test AUC, 2021Q3–2022Q4")
    a.legend(frameon=False, fontsize=6.8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig_learning")

# ------------------------------------------------------------------ Loss / kernel studies
studies = glob.glob("results/losses/*.csv")
if studies:
    S = pd.concat([pd.read_csv(p) for p in studies])
    LS = S.groupby(["study", "variant"]).agg(auc=("auc", "mean"), sd=("auc", "std"), n=("auc", "size"),
                                              acc=("acc", "mean"), up=("up_rate", "mean")).reset_index()
    LS["lo"] = LS.auc - 1.96 * LS.sd / np.sqrt(LS.n); LS["hi"] = LS.auc + 1.96 * LS.sd / np.sqrt(LS.n)
    LS.to_csv(f"{TAB}/loss_kernel.csv", index=False)
    pretty = {"log_loss": "log loss (logistic)", "hinge": "hinge", "modified_huber": "modified Huber",
              "squared_hinge": "squared hinge", "perceptron": "perceptron", "bce": "log loss (BCE)", "focal": "focal loss",
              "mse_ret": "MSE on return", "unweighted": "log loss", "class-balanced": "class-balanced log loss",
              "fit only |r|>1%": "fit only on |r|>1%", "ridge regression on return": "ridge regression on return",
              "binary:logistic (log loss)": "log loss", "reg:squarederror on return": "MSE on return",
              "reg:pseudohuber on return": "pseudo-Huber on return", "binary:hinge": "hinge"}
    panels = [("Linear model: surrogate loss", ["Linear: surrogate loss"]),
              ("Ridge: weights, filter, regression", ["Ridge logit: weighting / label filter", "Classify direction vs regress return"]),
              ("MLP 1x32: training loss", ["MLP 1x32: training loss"]),
              ("XGBoost: objective", ["XGBoost: objective"]),
              ("SVM: kernel", ["SVM kernel"])]
    fig, axs = plt.subplots(2, 3, figsize=(W2 * 1.1, 3.9), gridspec_kw=dict(wspace=1.15, hspace=0.6))
    for a, (title, sts) in zip(axs.ravel(), panels):
        d = LS[LS.study.isin(sts)].sort_values("auc")
        y = np.arange(len(d))
        a.hlines(y, d.lo, d.hi, color=PAL[0], lw=1.3)
        a.plot(d.auc, y, "o", color=PAL[0], ms=4, mec="white", mew=0.7)
        a.set_yticks(y); a.set_yticklabels([pretty.get(v, v) for v in d.variant], fontsize=7.4)
        a.axvline(0.5, color="#333", lw=0.6); a.set_xlim(0.48, 0.57); a.set_xticks([0.50, 0.53, 0.56])
        a.set_title(title, fontsize=7.6, loc="left"); a.grid(axis="y", visible=False)
        a.set_ylim(-0.6, len(d) - 0.4)
    axs[1, 2].set_visible(False)
    for a in axs[1, :2]:
        a.set_xlabel("mean quarterly test AUC (95% CI)", fontsize=7.2)
    save(fig, "fig_losses")

# ------------------------------------------------------------------ Meta-labeling / change-point gate
if os.path.exists("results/meta/coverage.csv"):
    M = pd.read_csv("results/meta/coverage.csv")
    A = pd.read_csv("results/meta/gate_auc.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), sharey=False, gridspec_kw=dict(wspace=0.32))
    for a, per, title in [(axs[0], "dev_FX", "Development"), (axs[1], "oos_FX", "Final out-of-sample")]:
        d = M[M.period == per]
        if d.empty:
            a.set_visible(False); continue
        w = d.assign(c=d.acc * d.n_acc).groupby(["gate", "coverage"])[["c", "n_acc"]].sum()
        acc = (w.c / w.n_acc).unstack(0)
        for gname, col, ls in [("base", PAL[0], "-"), ("+CP", PAL[1], "-"), ("+noise", GRAY, (0, (3, 2)))]:
            a.plot(acc.index * 100, acc[gname] * 100, marker="o", ms=3, color=col, ls=ls,
                   label={"base": "gate: baseline inputs", "+CP": "gate: + change-point features", "+noise": "gate: + 5 noise columns"}[gname])
        a.set_xlabel("coverage (% of forecasts kept, most trusted first)", fontsize=7.5); a.set_ylabel("accuracy of kept forecasts (%)")
        a.set_title(title)
    axs[0].legend(frameon=False, fontsize=6.8)
    save(fig, "fig_meta")
    ga = A.groupby(["period", "gate"]).apply(lambda g: np.average(g.gate_auc, weights=g.n)).unstack()
    ga.to_csv(f"{TAB}/meta_gate_auc.csv")

json.dump(summary, open(f"{TAB}/summary.json", "w"), indent=1, default=float)
print("done")

# ------------------------------------------------------------------ numbers.tex (macros used in the text)
if "dev_FX" in res and "oos_FX" in res:
    bd, bo = res["dev_FX"][2].set_index("model"), res["oos_FX"][2].set_index("model")
    Dd, Do = res["dev_FX"][1], res["oos_FX"][1]
    win = lambda m: int((Dd[Dd.model == m].test_auc > 0.5).sum() + (Do[Do.model == m].test_auc > 0.5).sum())
    nml = len([m for m in bd.index if m in SPECS]) + 1  # + GRU
    mac = dict(nModels=str(nml), nDevRows=f"{bd.n.iloc[0]:,}".replace(",", "{,}"), nOosRows=f"{bo.n.iloc[0]:,}".replace(",", "{,}"),
               nTrials="30", devSVMauc=f"{bd.loc['RBF SVM','auc']:.3f}", oosSVMauc=f"{bo.loc['RBF SVM','auc']:.3f}",
               devMajLL=f"{bd.loc['Majority (always up)','logloss']:.3f}", oosMajLL=f"{bo.loc['Majority (always up)','logloss']:.3f}",
               foldWinRidge=str(win("Logit L2 (ridge)")), foldWinET=str(win("Extra trees")))
    if os.path.exists("results/meta/gate_auc.csv"):
        A = pd.read_csv("results/meta/gate_auc.csv")
        ga = A[A.period == "oos_FX"].groupby("gate").apply(lambda g: np.average(g.gate_auc, weights=g.n))
        mac.update(gateCP=f"{ga['+CP']:.3f}", gateNoise=f"{ga['+noise']:.3f}", gateBase=f"{ga['base']:.3f}")
    with open(f"{TAB}/numbers.tex", "w") as fh:
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ------------------------------------------------------------------ tuning table
def blk_pool(tag, m):
    p = f"results/{tag}/{fname(m)}_diag.csv"
    if not os.path.exists(p):
        return None
    from sklearn.metrics import roc_auc_score
    g = pd.read_csv(p); d = pd.read_parquet(p.replace("_diag.csv", "_pred.parquet"))
    return g.test_auc.mean(), roc_auc_score(d.y, d.p), g.val_auc.mean() if "val_auc" in g else np.nan


tl = []
for m in ["Logit L2 (ridge)", "Logit L1 (lasso)", "Logit elastic net", "kNN", "RBF SVM", "Random forest", "Extra trees",
          "XGBoost", "LightGBM", "CatBoost", "MLP 1x", "MLP 3x", "MLP 5x"]:
    cells = [m]
    r = {t: blk_pool(t, m) for t in ["dev_FX_default", "dev_FX", "dev_FX_cv3"]}
    for t in ["dev_FX_default", "dev_FX", "dev_FX_cv3"]:
        cells.append("--" if r[t] is None else f"{r[t][0]:.3f} ({r[t][1]:.3f})")
    for t in ["dev_FX", "dev_FX_cv3"]:
        cells.append("--" if r[t] is None else f"{r[t][2]:.3f}")
    tl.append(" & ".join(cells) + r" \\")
open(f"{TAB}/tuning.tex", "w").write("\n".join(tl) + "\n\\bottomrule\n")
print("tuning table written")

# ------------------------------------------------------------------ extensions (horizon, window, retraining, new data)
if os.path.exists("results/extension_summary.csv"):
    X = pd.read_csv("results/extension_summary.csv")
    H = X[X.experiment == "Horizon"].copy()
    H["h"] = H.variant.str.replace("h", "").astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw=dict(wspace=0.95, width_ratios=[1, 1.25]))
    a = axs[0]
    for (m, per), g in H.groupby(["model", "period"]):
        g = g.sort_values("h")
        col = FCOL["Linear"] if m.startswith("Logit") else FCOL["Bagging"]
        ls = "-" if per == "dev" else (0, (3, 2))
        lab = f"{'Ridge' if m.startswith('Logit') else 'Extra trees'}, {'2019–22' if per == 'dev' else '2023–26'}"
        a.plot(g.h, g.new_auc, marker="o", ms=3, color=col, ls=ls, label=lab)
        a.fill_between(g.h, g.d_lo, g.d_hi, color=col, alpha=0.08, lw=0)
    a.set_xscale("log"); a.set_xticks([1, 4, 24, 72, 168]); a.set_xticklabels(["1h", "4h", "1d", "3d", "1w"]); a.minorticks_off()
    a.axhline(0.5, color="#333", lw=0.6); a.set_ylabel("pooled test AUC"); a.set_xlabel("forecast horizon")
    a.set_title("(a) Signal decays with the horizon", fontsize=8.5); a.legend(frameon=False, fontsize=6.3, loc="lower left")
    a = axs[1]
    E2 = X[X.experiment != "Horizon"].copy()
    short = {"Training window 2023-26": "Expanding window\n(all data since 2017)", "Retraining frequency 2023-26": "Monthly instead of\nquarterly retraining",
             "New information 2021-26": "+ funding rate, ETH\n(2021–26)", "New information 2023-26": "+ funding, ETH,\nopen interest (2023–26)"}
    exps = list(short)
    mods = ["Logit L2 (ridge)", "Extra trees", "XGBoost", "CatBoost", "MLP 1x"]
    mlab = {"Logit L2 (ridge)": "Ridge", "Extra trees": "Extra trees", "XGBoost": "XGBoost", "CatBoost": "CatBoost", "MLP 1x": "MLP 1x"}
    seen = set()
    for i, e in enumerate(exps):
        g = E2[E2.experiment == e]
        for j, m in enumerate(mods):
            r = g[g.model == m]
            if r.empty:
                continue
            r = r.iloc[0]
            y = i + (j - 2) * 0.15
            col = FCOL[FAMILY[m]]
            a.plot([r.d_lo, r.d_hi], [y, y], color=col, lw=1.2)
            a.plot(r.d_auc, y, "s" if m == "CatBoost" else "o", ms=3.5, color=col, mec="white", mew=0.5,
                   label=mlab[m] if m not in seen else None)
            seen.add(m)
    a.axvline(0, color="#333", lw=0.6)
    a.set_yticks(range(len(exps))); a.set_yticklabels([short[e] for e in exps], fontsize=7); a.invert_yaxis()
    a.set_xlabel("change in pooled test AUC vs. main protocol (95% CI)"); a.grid(axis="y", visible=False)
    a.set_title("(b) Paired changes, same test hours", fontsize=8.5)
    a.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=5, handletextpad=0.1, columnspacing=0.7)
    save(fig, "fig_extensions")
