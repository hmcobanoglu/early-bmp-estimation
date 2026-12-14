"""Figures for the revised manuscript (vector PDF + 600 dpi PNG).

Figure 1 study workflow, data hierarchy and estimation methods on one curve
Figure 2 fixed-day error, kinetic progress and rate-triggered estimates
Figure 3 day-10 cellulose yield and estimation error
Figure 4 2023-2024 study
Fig. S1 completion curves; Fig. S2 fixed-day error of all methods by class
Graphical abstract

Run after r01-r07: python -I revision/code/r08_figures.py
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors      # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
from bmp_early import cases as CS        # noqa: E402

R = ROOT / "03_outputs_v2"
O = ROOT / "revision" / "outputs"
FIG = ROOT / "revision" / "manuscript" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"
COL = {"locked": "#1f5fa8", "P0": "#55534d", "P1": "#14805a", "P2": "#d08c00", "C1": "#c2588a"}
MRK = {"locked": "o", "P0": "s", "P1": "^", "P2": "D", "C1": "v"}
NAME = {"locked": "Residual-corrected first-order model", "P0": "Last observed net yield",
        "P1": "Class-completion ratio", "P2": "Lag-adjusted first-order fit",
        "C1": "Cellulose-adjusted class-completion ratio"}
CLS = [("readily", "Microcrystalline cellulose"), ("feed", "Animal feeds"), ("straw", "Wheat straw")]
CC = {"readily": "#2a6fb8", "feed": "#2e9e6b", "straw": "#d9652b"}
CNAME = {"readily": "Cellulose", "feed": "Animal feeds", "straw": "Wheat straw"}
UNIT = r"mL CH$_4$ g$^{-1}$ VS"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def save(fig, name, dpi=600):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel(ax, letter, x=-0.14, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def box(ax, x, y, w, h, text, fc="#f4f3ef", ec=MUTED, fs=6.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))


# ------------------------------------------------------------------ Figure 1
def fig_workflow():
    df, curves = pickle.load(open(R / "iis" / "iis_cases.pkl", "rb"))
    fig = plt.figure(figsize=(7.48, 7.2))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 0.95], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel(ax, "A", x=0.0, y=0.98)
    # data hierarchy
    ax.text(0.015, 0.93, "Data hierarchy", fontsize=7.2, color=INK, fontweight="bold")
    hier = [("Laboratory", "participant of an inter-laboratory study"),
            ("Test", "one incubation run with blanks and\na cellulose control (one data file in 2023–2024)"),
            ("Condition", "one substrate at one ISR in one test;\nunit of estimation and evaluation"),
            ("Bottle", "replicate bottle\n(usually three per condition)")]
    for i, (h, s) in enumerate(hier):
        x, y = 0.005 + 0.012 * i, 0.80 - 0.135 * i
        box(ax, x, y, 0.33 - 0.024 * i, 0.105, f"{h}\n{s}", fs=5.6, fc=["#e6eef8", "#edf4ee", "#fbf0e6", "#f4f3ef"][i])
    # flow
    X0 = 0.36
    ax.text(X0, 0.93, "Analysis workflow", fontsize=7.2, color=INK, fontweight="bold")
    box(ax, X0, 0.79, 0.29, 0.11, "2016–2018 study\n37 laboratories, 124 tests,\n426 conditions", fc="#e6eef8")
    box(ax, X0, 0.62, 0.29, 0.11, "Reference BMP at the 1% net 3 d\ncriterion; cellulose validation\n206 accepted conditions, 27 laboratories")
    box(ax, X0, 0.43, 0.29, 0.13, "Fixed-day estimates, test days 5–21\nfive methods, leave-one-laboratory-out\ncross-validation", fc="#edf4ee")
    box(ax, X0, 0.28, 0.29, 0.09, "Methods calibrated on all accepted\nconditions and fixed", fc="#edf4ee")
    for y0, y1 in ((0.79, 0.73), (0.62, 0.56), (0.43, 0.37)):
        arrow(ax, X0 + 0.145, y0, X0 + 0.145, y1)
    X1 = 0.675
    box(ax, X1, 0.79, 0.32, 0.11, "2023–2024 study\n31 laboratories, 205 conditions", fc="#e6eef8")
    box(ax, X1, 0.60, 0.32, 0.13, "Primary set: accepted non-cellulose\nconditions, first round, non-reference\nlaboratories (16 conditions, 6 laboratories)")
    box(ax, X1, 0.43, 0.32, 0.11, "Evaluation of the fixed methods on\nday 10 (prespecified primary result)", fc="#edf4ee")
    arrow(ax, X1 + 0.16, 0.79, X1 + 0.16, 0.73)
    arrow(ax, X1 + 0.16, 0.60, X1 + 0.16, 0.54)
    arrow(ax, X0 + 0.29, 0.325, X1 + 0.06, 0.43)
    box(ax, X0, 0.05, 0.635, 0.16, "Kinetic progress (exploratory, developed after both datasets were examined)\n"
        "relative production rate over the preceding 3 d, $r_3$; estimate when $r_3$ falls below "
        r"$\theta$" "\ncompletion factors from 2016–2018, applied unchanged to 2023–2024",
        fc="#fbf0e6", fs=5.9)
    arrow(ax, X0 + 0.145, 0.28, X0 + 0.145, 0.21)
    arrow(ax, X1 + 0.16, 0.43, X1 + 0.16, 0.21)
    ax.text(0.015, 0.20, "Blanks: inoculum-only bottles of the same\ntest, used for the net specific methane\n"
            "production. Cellulose control: positive\ncontrol bottles of the same test.", fontsize=5.9, color=MUTED, va="top")

    # B: methods on one curve
    b = fig.add_subplot(gs[1])
    key = ("21", 255, "SD|2")
    ck = {(str(k[0]), k[1], k[2]): v for k, v in curves.items()}
    tt, yy = ck[key]
    pr = pd.read_csv(R / "iis" / "iis_lolo_predictions.csv", dtype={"lab": str})
    p10 = pr[(pr.lab == key[0]) & (pr.test == key[1]) & (pr.material == key[2]) & (pr.day == 10)].iloc[0]
    tr = pd.read_csv(O / "iis_rate_trigger_lolo.csv", dtype={"lab": str})
    t3 = tr[(tr.lab == key[0]) & (tr.test == key[1]) & (tr.material == key[2]) & (tr.thr == 0.03)].iloc[0]
    bref, tstar = p10.ystar, p10.tstar
    m10 = tt <= 10
    b.plot(tt[~m10], yy[~m10], color="#c9c7bf", lw=1.2, zorder=1)
    b.plot(tt[m10], yy[m10], "o-", color=INK, ms=2.5, lw=1.2, zorder=3, label="Net SMP observed up to day 10")
    b.axhline(bref, color=MUTED, lw=0.8, ls=":")
    b.text(39.5, bref + 5, f"reference BMP at the 1% net 3 d criterion ({bref:.0f} {UNIT}, day {tstar:.0f})",
           fontsize=6.2, color=INK, ha="right")
    b.axvline(10, color=GRID, lw=1.0, zorder=0)
    b.plot(10, p10.y_t, "s", color=COL["P0"], ms=5, zorder=4)
    b.annotate(f"last observed net yield {p10.y_t:.0f}", (10, p10.y_t), xytext=(11.2, p10.y_t - 38),
               fontsize=6.2, color=COL["P0"], arrowprops=dict(arrowstyle="-", color=COL["P0"], lw=0.5))
    b.plot(10, p10.P1, "^", color=COL["P1"], ms=5, zorder=4)
    b.annotate(f"class-completion ratio {p10.P1:.0f}\n(yield / mean completion of\ntraining straw curves at day 10)",
               (10, p10.P1), xytext=(0.8, p10.P1 + 22), fontsize=6.0, color=COL["P1"],
               arrowprops=dict(arrowstyle="-", color=COL["P1"], lw=0.5))
    # first-order extrapolation drawn from the day-10 fit
    xx = np.linspace(p10.tau, 40, 200)
    if np.isfinite(p10.A) and np.isfinite(p10.k):
        b.plot(xx, p10.y_tau + p10.A * (1 - np.exp(-p10.k * (xx - p10.tau))), ls="--", color=COL["P2"], lw=1.0,
               label="Lag-adjusted first-order fit to the day-10 curve")
    b.plot(10.25, p10.locked, "o", color=COL["locked"], ms=5, zorder=4)
    b.annotate(f"residual-corrected first-order model {p10.locked:.0f}", (10.25, p10.locked),
               xytext=(0.8, 185), fontsize=6.2, color=COL["locked"],
               arrowprops=dict(arrowstyle="-", color=COL["locked"], lw=0.5))
    b.plot(t3.t_trig, t3.y_trig, "D", color="#b04a17", ms=4.5, zorder=4)
    b.plot(t3.t_trig, t3.est_class, "D", mfc="white", color="#b04a17", ms=4.5, zorder=4)
    b.annotate(f"$r_3$ < 0.03 d$^{{-1}}$ on day {t3.t_trig:.0f}: yield {t3.y_trig:.0f}\n"
               f"rate-triggered estimate {t3.est_class:.0f} (yield / {t3.phi_c:.3f})",
               (t3.t_trig, t3.y_trig), xytext=(t3.t_trig + 1.5, t3.y_trig - 85), fontsize=6.2, color="#b04a17",
               arrowprops=dict(arrowstyle="-", color="#b04a17", lw=0.5))
    b.set_xlim(0, 40)
    b.set_ylim(0, bref * 1.38)
    b.set_xlabel("Test day (d)")
    b.set_ylabel(f"Net SMP ({UNIT})")
    b.legend(frameon=False, fontsize=6.2, loc="lower right")
    panel(b, "B", x=-0.07)
    style(b)
    save(fig, "Figure_1")




# ------------------------------------------------------------------ Figure 2
def fig_fixed():
    m = pd.read_csv(R / "results" / "metrics.csv")
    m = m[m.set == "IIS_LOLO_validated"]
    dls = json.load(open(R / "results" / "additional_results.json"))["between_lab_abs_log_dev_IIS"]
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.9), sharey=True)
    offs = {k: o for k, o in zip(COL, np.linspace(-0.6, 0.6, len(COL)))}
    for i, (ax, (c, title)) in enumerate(zip(axes, CLS)):
        d = m[m.cls == c]
        for meth in COL:
            x = d[d.method == meth].sort_values("day")
            main = meth in ("locked", "P1", "P0")
            ax.errorbar(x.day + offs[meth], x.mae_log, yerr=[x.mae_log - x.ci_lo, x.ci_hi - x.mae_log],
                        color=COL[meth], marker=MRK[meth], ms=3.8 if main else 3, lw=1.3 if main else 0.7,
                        alpha=1.0 if main else 0.6, elinewidth=0.7, capsize=1.5, label=NAME[meth], zorder=3 if main else 2)
        ax.axhline(dls[c], color=INK, lw=0.9, ls="--", zorder=1)
        ax.text(3.8, dls[c] * 0.86, f"between-laboratory\ndeviation {dls[c]:.3f}", fontsize=5.6, color=INK, ha="left", va="top")
        x0 = d[(d.method == "locked") & (d.day == 10)]
        ax.set_title(f"({'ABC'[i]}) {title}\n({int(x0.n_est.iloc[0])} of {int(x0.n_cases.iloc[0])} conditions estimated; {int(x0.G.iloc[0])} labs)",
                     fontsize=7.0, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(0.008, 2.2)
        ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0])
        ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1"])
        ax.set_xticks([5, 7, 10, 14, 21])
        ax.set_xlim(3.5, 23.5)
        ax.set_xlabel("Test day (d)")
        style(ax)
        if i == 2:
            sec = ax.secondary_yaxis("right", functions=(lambda v: v, lambda v: v))
            ticks = [0.01, 0.03, 0.1, 0.3, 1.0]
            sec.set_yticks(ticks)
            sec.set_yticklabels([f"{100 * (np.exp(t) - 1):.0f}%" for t in ticks], fontsize=7)
            sec.set_ylabel("Multiplicative deviation, exp(MALE) − 1", fontsize=7, color=INK)
            sec.tick_params(colors=MUTED)
    axes[0].set_ylabel("Mean absolute log error")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.2))
    save(fig, "Figure_2")


# ------------------------------------------------------------------ Figure 3
def fig_kinetic():
    from matplotlib.lines import Line2D
    m = pd.read_csv(R / "results" / "metrics.csv")
    band = pd.read_csv(O / "error_by_rate_band.csv")
    fx = pd.read_csv(O / "iis_fixedday_with_r3.csv")
    S = pd.read_csv(O / "iis_rate_trigger_summary.csv")
    ds = pd.read_csv(O / "dasilva_summary_lag.csv")
    L = pd.read_csv(O / "training_size_summary.csv")
    MT = pd.read_csv(O / "matched_timing.csv")
    K = pd.read_csv(O / "first_order_k_full_curves.csv")
    T2 = json.load(open(O / "table2_values.json"))
    fig = plt.figure(figsize=(7.48, 6.2))
    gs = GridSpec(2, 3, figure=fig, hspace=0.62, wspace=0.5)
    ttl = dict(fontsize=7.0, color=INK, loc="left", pad=8)
    # A completion vs relative rate
    a = fig.add_subplot(gs[0, 0])
    v = fx[(fx.status == "validated") & np.isfinite(fx.r3) & (fx.r3 > 0)]
    for c, _ in CLS:
        x = v[v.cls == c]
        a.scatter(x.r3, x.f, s=4, color=CC[c], alpha=0.35, lw=0, label=CNAME[c])
    rr = np.logspace(np.log10(0.003), np.log10(0.3), 100)
    kmed = K.groupby("cls").k.median()
    for c, _ in CLS:
        k = kmed[c]
        f = (1 / (1 + rr * 3 / np.expm1(3 * k))) / (1 / (1 + 0.01 * 3 / np.expm1(3 * k)))
        a.plot(rr, f, color=CC[c], lw=1.1)
    for th in (0.02, 0.03):
        a.axvline(th, color=INK, lw=0.6, ls=":")
    a.set_xscale("log")
    a.set_ylim(0.3, 1.12)
    a.set_xlim(0.003, 0.3)
    a.set_xlabel(r"$r_3$ on the test day (d$^{-1}$)")
    a.set_ylabel("Net SMP / reference BMP")
    a.set_title("A  Completion and kinetic progress", **ttl)
    a.legend(frameon=False, fontsize=5.6, loc="lower left", markerscale=2.5, handletextpad=0.2)
    style(a)
    # B error by rate band (corrected model)
    b = fig.add_subplot(gs[0, 1])
    order = ["(0.0, 0.005]", "(0.005, 0.01]", "(0.01, 0.02]", "(0.02, 0.03]", "(0.03, 0.05]", "(0.05, 0.08]", "(0.08, inf]"]
    lab = ["<0.005", "0.005", "0.01", "0.02", "0.03", "0.05", ">0.08"]
    for c, _ in CLS:
        x = band[(band.cls == c) & (band.method == "corrected") & (band.n >= 8)].set_index("band")
        keep = [o for o in order if o in x.index]
        xs = [order.index(o) + {"readily": -0.18, "feed": 0, "straw": 0.18}[c] for o in keep]
        y = x.loc[keep]
        b.errorbar(xs, y.male, yerr=[y.male - y.lo, y.hi - y.male], fmt="o", color=CC[c], ms=3, elinewidth=0.6, capsize=1.2)
    b.set_yscale("log")
    b.set_ylim(0.005, 0.6)
    b.set_yticks([0.01, 0.03, 0.1, 0.3])
    b.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
    b.set_xticks(range(len(order)))
    b.set_xticklabels(lab, fontsize=5.6, rotation=45)
    b.set_xlabel(r"$r_3$ band, lower limit (d$^{-1}$)")
    b.set_ylabel("Mean absolute log error")
    b.set_title("B  Corrected model, days 5–21", **ttl)
    style(b)
    # C rate-triggered trade-off
    c_ = fig.add_subplot(gs[0, 2])
    for c, _ in CLS:
        x = S[(S.status == "validated") & (S.est == "est_class") & (S.cls == c)].sort_values("thr")
        c_.errorbar(x.saved_med, x.male, yerr=[x.male - x.lo, x.hi - x.male], color=CC[c], marker="o", ms=3, lw=1.0,
                    elinewidth=0.6, capsize=1.2)
        f10 = m[(m.set == "IIS_LOLO_validated") & (m.cls == c) & (m.method == "locked") & (m.day == 10)].iloc[0]
        lead10 = float(fx[(fx.status == "validated") & (fx.cls == c)].drop_duplicates(["lab", "test", "material"]).tstar.median() - 10)
        c_.errorbar(lead10, f10.mae_log, yerr=[[f10.mae_log - f10.ci_lo], [f10.ci_hi - f10.mae_log]], fmt="s",
                    mfc="white", color=CC[c], ms=3.5, elinewidth=0.6, capsize=1.2)
        q = ds[(ds.data == "iis") & (ds.status == "validated") & (ds.cls == c)].iloc[0]
        c_.errorbar(q.saved_med, q.male, yerr=[[q.male - q.lo], [q.hi - q.male]], fmt="x", color=CC[c], ms=4,
                    elinewidth=0.6, capsize=1.2)
    xs = S[(S.status == "validated") & (S.est == "est_class") & (S.cls == "straw")].sort_values("thr")
    for _, r in xs.iterrows():
        c_.text(r.saved_med + 0.4, r.male * 0.8, f"{r.thr:g}", fontsize=5.0, color=CC["straw"])
    hs = [Line2D([], [], color=MUTED, marker="o", ms=3, label=r"Rate-triggered, $\theta$ = 0.01–0.05"),
          Line2D([], [], color=MUTED, marker="s", mfc="white", ls="", ms=3.5, label="Corrected model, day 10"),
          Line2D([], [], color=MUTED, marker="x", ls="", ms=4, label="Threshold-time rule")]
    c_.legend(handles=hs, frameon=False, fontsize=5.3, loc="upper left")
    c_.set_yscale("log")
    c_.set_ylim(0.008, 1.2)
    c_.set_yticks([0.01, 0.03, 0.1, 0.3, 1])
    c_.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1"])
    c_.set_xticks([0, 5, 10, 15, 20])
    c_.set_xlim(0, 22)
    c_.set_xlabel("Median lead time (d)")
    c_.set_ylabel("Mean absolute log error")
    c_.set_title("C  Rate-triggered estimates", **ttl)
    style(c_)
    # D matched timing
    d = fig.add_subplot(gs[1, 0])
    x = MT[MT.thr == 0.03].reset_index(drop=True)
    names = {"unadjusted yield at trigger": "Yield",
             "time-indexed completion ratio at trigger": "Time\nratio",
             "rate-indexed completion factor at trigger": "Rate\nfactor",
             "class completion ratio on the class median trigger day": "Fixed\nday"}
    cols = ["#8a887f", COL["P1"], "#b04a17", "#a9c7a1"]
    for i, r in x.iterrows():
        d.bar(i, r.male, color=cols[i], width=0.62, yerr=[[r.male - r.lo], [r.hi - r.male]], capsize=2,
              error_kw={"elinewidth": 0.7})
    d.set_xticks(range(len(x)))
    d.set_xticklabels([names[s] for s in x.method], fontsize=5.4)
    d.set_ylabel("Mean absolute log error")
    d.set_title(r"D  Individual and class times, $\theta$ = 0.03", **ttl)
    style(d)
    # E training laboratories
    e = fig.add_subplot(gs[1, 1])
    for kind, col, mk, name in (("ratio_day10", COL["P1"], "^", "Class-completion ratio, day 10"),
                                ("rate3", "#b04a17", "D", r"Rate-triggered, $\theta$ = 0.03")):
        x = L[L.kind == kind].sort_values("n_train")
        e.fill_between(x.n_train, x.q10, x.q90, color=col, alpha=0.18, lw=0)
        e.plot(x.n_train, x.male_med, marker=mk, color=col, ms=3, lw=1.0, label=name)
    e.set_xscale("log")
    e.set_xticks([1, 2, 3, 5, 10, 26])
    e.set_xticklabels(["1", "2", "3", "5", "10", "26"])
    e.set_ylim(0, 0.2)
    e.set_xlabel("Calibration laboratories")
    e.set_ylabel("Mean absolute log error")
    e.set_title("E  Calibration data", **ttl)
    e.legend(frameon=False, fontsize=5.4, loc="upper right")
    style(e)
    # F failing tests
    f_ = fig.add_subplot(gs[1, 2])
    keys = [("2016--2018, failing the cellulose criteria, day 10|P1", "Ratio\nday 10", COL["P1"]),
            ("2016--2018, failing the cellulose criteria, day 10|locked", "Model\nday 10", COL["locked"]),
            ("2016--2018, failing the cellulose criteria|rate0.02", r"$\theta$" "\n0.02", "#d9824f"),
            ("2016--2018, failing the cellulose criteria|rate0.03", r"$\theta$" "\n0.03", "#b04a17")]
    for i, (k, lab_, col) in enumerate(keys):
        st = T2[k]
        f_.bar(i, st["male"], color=col, width=0.62, yerr=[[st["male"] - st["lo"]], [st["hi"] - st["male"]]],
               capsize=2, error_kw={"elinewidth": 0.7})
    f_.set_xticks(range(4))
    f_.set_xticklabels([k[1] for k in keys], fontsize=5.6)
    f_.set_ylabel("Mean absolute log error")
    f_.set_title("F  Tests failing the cellulose criteria", **ttl)
    style(f_)
    save(fig, "Figure_3")


def _cel_scatter(b, d):
    b.axvspan(0, 0.9, color="#f6e7d3", lw=0, zorder=0)
    for st, fc, lab in (("validated", "#1f5fa8", "Accepted test"), ("outside_qc", "none", "Test failing the criteria")):
        x = d[d.status == st]
        b.scatter(x.cel_ratio, x.e, s=9, facecolor=fc, edgecolor="#1f5fa8", lw=0.6, alpha=0.75, label=lab, zorder=3)
    b.axvline(0.9, color=INK, lw=0.8, ls="--")
    b.axhline(0, color=MUTED, lw=0.7)
    b.set_xlim(0, 1.5)
    b.set_ylim(-1.6, 0.95)
    b.set_xlabel("Day-10 cellulose ratio", fontsize=7.5)
    b.set_ylabel("Signed log error, day 10", fontsize=7.5)
    b.legend(frameon=True, framealpha=1, edgecolor="white", fontsize=6.0, loc="upper right")
    style(b)


def _cel_groups(c, d):
    d["grp"] = pd.cut(d.cel_ratio, [0, 0.9, 1.1, 9], labels=["< 0.9", "0.9–1.1", "> 1.1"])
    rng = np.random.default_rng(3)
    for j, col in enumerate(("locked", "P1")):
        xs, ms, lo, hi = [], [], [], []
        for i, (g, x) in enumerate(d.groupby("grp", observed=True)):
            x = x[np.isfinite(x[col]) & (x[col] > 0)]
            per = np.abs(np.log(x[col] / x.ystar)).groupby(x.lab).mean()
            bs = [rng.choice(per.values, len(per)).mean() for _ in range(2000)]
            xs.append(i + (j - 0.5) * 0.28)
            ms.append(per.mean())
            lo.append(per.mean() - np.percentile(bs, 2.5))
            hi.append(np.percentile(bs, 97.5) - per.mean())
        c.errorbar(xs, ms, yerr=[lo, hi], fmt=MRK[col], color=COL[col], ms=4.2, capsize=2, elinewidth=0.8,
                   label={"locked": "Corrected model", "P1": "Class-completion ratio"}[col])
    ns = d.groupby("grp", observed=True).agg(n=("e", "size"), g=("lab", "nunique"))
    c.set_xticks(range(3))
    c.set_xticklabels([f"{k}\n{r.n} cond., {r.g} labs" for k, r in ns.iterrows()], fontsize=6.0)
    c.set_xlabel("Day-10 cellulose ratio group", fontsize=7.5)
    c.set_ylabel("Mean absolute log error, day 10", fontsize=7.5)
    c.set_ylim(0, 0.75)
    T = json.load(open(R / "results" / "review_checks.json"))["E_test_level"]
    c.text(0.97, 0.97, "Tests failing the criteria\n"
           f"ratio < 0.9: {T['low_other']} of {T['low_other'] + T['low_validated']}\n"
           f"ratio ≥ 0.9: {T['not_low_other']} of {T['not_low_other'] + T['not_low_validated']}",
           transform=c.transAxes, ha="right", va="top", fontsize=5.8, color=INK,
           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6))
    c.legend(frameon=False, fontsize=5.8, loc="center", bbox_to_anchor=(0.62, 0.4))
    style(c)


# ------------------------------------------------------------------ Figure 4
def fig_external():
    d = pd.read_csv(R / "results" / "cellulose_ratio_day10.csv", dtype={"lab": str}).dropna(subset=["cel_ratio"])
    d = d[np.isfinite(d.locked) & (d.locked > 0)]
    d["e"] = np.log(d.locked / d.ystar)
    p = pd.read_csv(R / "il" / "il_predictions.csv", dtype={"lab": str})
    p["eval_lab"] = p.lab.str.startswith("E")
    val = p[(p.status == "validated") & (p.base != CS.CEL_IL) & p.sync]
    prim = val[(val["round"] == 1) & val.eval_lab]
    other = val[~((val["round"] == 1) & val.eval_lab)]
    tr = pd.read_csv(O / "il_rate_trigger.csv", dtype={"lab": str})
    tr = tr[(tr.status == "validated") & (tr.thr == 0.03)]
    trp = tr[(tr["round"] == 1) & tr.eval_lab & tr.sync]
    tro = tr[~((tr["round"] == 1) & tr.eval_lab & tr.sync)]
    mats = ["Rabbit feed", "Sunflower seeds", "Wheat straw"]
    mk = dict(zip(mats, ["o", "s", "^"]))
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)
    a = fig.add_subplot(gs[0, 0])
    _cel_scatter(a, d)
    a.set_title("A  2016–2018, corrected model", fontsize=7.4, color=INK, loc="left")
    b = fig.add_subplot(gs[0, 1])
    _cel_groups(b, d)
    b.set_title("B  2016–2018, by cellulose ratio", fontsize=7.4, color=INK, loc="left")
    lim = (150, 750)
    for k in range(2):
        ax = fig.add_subplot(gs[1, k])
        if k == 0:
            dd = prim[prim.day == 10]
            ax.scatter(other[other.day == 10].ystar, other[other.day == 10].locked, s=11, facecolor="none",
                       edgecolor="#a9a8a0", lw=0.7, label="Other accepted conditions", zorder=1)
            for mat in mats:
                x = dd[dd.base == mat]
                ax.errorbar(x.ystar, x.locked, yerr=[x.locked - x.pi_lo, x.pi_up - x.locked], fmt=mk[mat], ms=4.2,
                            color="#1f5fa8", mec="white", mew=0.5, elinewidth=0.7, capsize=1.5, label=mat, zorder=3)
            e = np.abs(np.log(dd.locked / dd.ystar)).groupby(dd.lab).mean().mean()
            cov = int(((dd.ystar >= dd.pi_lo) & (dd.ystar <= dd.pi_up)).sum())
            txt = f"MALE {e:.3f}\ninside interval {cov}/{len(dd)}"
            title = "C  2023–2024, corrected model, day 10"
        else:
            ax.scatter(tro.ystar, tro.est_class, s=11, facecolor="none", edgecolor="#a9a8a0", lw=0.7, zorder=1)
            for mat in mats:
                x = trp[trp.material.str.startswith(mat)]
                ax.scatter(x.ystar, x.est_class, marker=mk[mat], s=20, color="#b04a17", edgecolor="white", lw=0.5, zorder=3)
            e = np.abs(np.log(trp.est_class / trp.ystar)).groupby(trp.lab).mean().mean()
            txt = f"MALE {e:.3f}\nmedian lead time {trp.saved.median():.0f} d"
            title = r"D  2023–2024, rate-triggered, $\theta$ = 0.03 d$^{-1}$"
        xx = np.array(lim)
        ax.plot(xx, xx, color=INK, lw=0.8)
        ax.plot(xx, xx * 1.1, color=MUTED, lw=0.6, ls="--")
        ax.plot(xx, xx * 0.9, color=MUTED, lw=0.6, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=7.4, color=INK, loc="left")
        ax.text(0.97, 0.04, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2, color=INK)
        ax.set_xlabel(f"Reference BMP ({UNIT})", fontsize=7.2)
        ax.set_ylabel(f"Early BMP estimate ({UNIT})", fontsize=7.2)
        if k == 0:
            ax.legend(frameon=False, fontsize=5.8, loc="upper left", handletextpad=0.3)
        style(ax)
    save(fig, "Figure_4")


# ------------------------------------------------------------------ supplementary figures
def fig_s_heatmaps():
    hm = pd.read_csv(R / "results" / "heatmap_lab_substrate_day10.csv", dtype={"lab": str}).set_index("lab")
    subs = ["CEL", "SA", "SB", "SC", "SD"]
    lab_names = {"CEL": "Cellulose", "SA": "Feed SA", "SB": "Feed SB", "SC": "Feed SC", "SD": "Wheat straw"}
    hm["mean_e"] = hm[subs].mean(axis=1)
    hm = hm.sort_values("mean_e")
    fig = plt.figure(figsize=(7.48, 2.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.18, 1.0], hspace=0.25)
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1], sharex=a0)
    im0 = a0.imshow(hm.cel_ratio.clip(0.2, 1.2).to_numpy()[None, :], aspect="auto", cmap="YlOrBr_r", vmin=0.2, vmax=1.2)
    a0.set_yticks([0])
    a0.set_yticklabels(["Day-10 cellulose ratio"], fontsize=6.5)
    a0.tick_params(axis="x", bottom=False, labelbottom=False)
    for s_ in a0.spines.values():
        s_.set_visible(False)
    for j, (lab, r) in enumerate(hm.iterrows()):
        if r.share_accepted == 0:
            a0.text(j, -0.75, "×", ha="center", va="bottom", fontsize=6, color=INK)
    norm = mcolors.TwoSlopeNorm(vmin=-0.6, vcenter=0, vmax=0.6)
    im1 = a1.imshow(np.ma.masked_invalid(hm[subs].T.to_numpy()), aspect="auto", cmap="RdBu", norm=norm)
    a1.set_facecolor("#ecebe6")
    a1.set_yticks(range(len(subs)))
    a1.set_yticklabels([lab_names[s_] for s_ in subs], fontsize=6.5)
    a1.set_xticks([])
    a1.set_xlabel(f"{len(hm)} laboratories, ordered by mean signed error (corrected model, day 10)", fontsize=6.8)
    for s_ in a1.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im1, ax=[a0, a1], fraction=0.02, pad=0.01)
    cb.set_label("Signed log error", fontsize=6.5)
    save(fig, "Figure_S2", dpi=300)
    h = pd.read_csv(R / "results" / "il_primary_day10.csv", dtype={"lab": str})
    labs = sorted(h.lab.unique())
    mats = ["Rabbit feed", "Sunflower seeds", "Wheat straw"]
    cols = [(mat, meth) for meth in ("e_P3", "e_P1") for mat in mats]
    M = np.full((len(labs), len(cols)), np.nan)
    for i, lab in enumerate(labs):
        for j, (mat, meth) in enumerate(cols):
            v = h[(h.lab == lab) & (h.base == mat)][meth]
            if len(v):
                M[i, j] = v.mean()
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    im = ax.imshow(np.ma.masked_invalid(M), cmap="RdBu", norm=mcolors.TwoSlopeNorm(vmin=-0.4, vcenter=0, vmax=0.4), aspect="auto")
    ax.set_facecolor("#ecebe6")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, ("+0.00" if abs(M[i, j]) < 0.005 else f"{M[i, j]:+.2f}").replace("-", "−"), ha="center", va="center", fontsize=6.3,
                        color="white" if abs(M[i, j]) > 0.25 else INK)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels([f"Lab {i + 1}" for i in range(len(labs))], fontsize=6.3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["Rabbit\nfeed", "Sunflower\nseeds", "Wheat\nstraw"] * 2, fontsize=6.3)
    ax.axvline(2.5, color="white", lw=2.5)
    ax.text(1, -0.7, "Corrected model", ha="center", fontsize=6.6)
    ax.text(4, -0.7, "Class-completion ratio", ha="center", fontsize=6.6)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Signed log error, day 10", fontsize=6.3)
    save(fig, "Figure_S3", dpi=300)


def fig_s1():
    df, curves = pickle.load(open(R / "iis" / "iis_cases.pkl", "rb"))
    refs = df.drop_duplicates(["lab", "test", "material"])
    refs = refs[refs.status == "validated"]
    grid = np.arange(0, 41, 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.5), sharey=True)
    for ax, (c, title) in zip(axes, CLS):
        sub = refs[refs.cls == c]
        vals = []
        for _, r in sub.iterrows():
            tt, yy = curves[(r.lab, r.test, r.material)]
            v = np.interp(grid, tt, yy) / r.ystar
            v[grid > tt.max()] = np.nan
            vals.append(v)
        V = np.vstack(vals)
        q = np.nanpercentile(V, [10, 25, 50, 75, 90], axis=0)
        ax.fill_between(grid, q[0], q[4], color="#cde2fb", lw=0, label="10th–90th percentile")
        ax.fill_between(grid, q[1], q[3], color="#86b6ef", lw=0, label="Interquartile range")
        ax.plot(grid, q[2], color="#184f95", lw=1.6, label="Median")
        ts = sub.tstar.median()
        ax.axvline(ts, color=INK, lw=0.8, ls="--")
        ax.set_title(f"{title}\n(n = {len(sub)}; {sub.lab.nunique()} laboratories)", fontsize=8, color=INK)
        ax.set_xlabel("Test day (d)")
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 1.1)
        style(ax)
    axes[0].set_ylabel("Net SMP / reference BMP")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.17))
    save(fig, "Figure_S1", dpi=300)


def graphical_abstract():
    fx = pd.read_csv(O / "iis_fixedday_with_r3.csv")
    S = pd.read_csv(O / "iis_rate_trigger_summary.csv")
    m = pd.read_csv(R / "results" / "metrics.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.1, 1]})
    v = fx[(fx.status == "validated") & np.isfinite(fx.r3) & (fx.r3 > 0)]
    for c, _ in CLS:
        x = v[v.cls == c]
        a1.scatter(x.r3, x.f, s=4, color=CC[c], alpha=0.35, lw=0, label=CNAME[c])
    a1.axvline(0.03, color=INK, lw=0.7, ls=":")
    a1.text(0.032, 0.34, "estimate\nhere", fontsize=6, color=INK)
    a1.set_xscale("log")
    a1.set_xlim(0.003, 0.3)
    a1.set_ylim(0.3, 1.12)
    a1.set_xlabel("Mean daily methane production in the last 3 days,\nrelative to the cumulative yield (per day)", fontsize=6.8)
    a1.set_ylabel("Share of the final BMP already produced", fontsize=6.8)
    a1.legend(frameon=False, fontsize=6.0, loc="lower left", markerscale=2.5)
    style(a1)
    rows = []
    for c, _ in CLS:
        f10 = m[(m.set == "IIS_LOLO_validated") & (m.cls == c) & (m.method == "locked") & (m.day == 10)].iloc[0]
        r3 = S[(S.status == "validated") & (S.est == "est_class") & (S.cls == c) & (S.thr == 0.03)].iloc[0]
        rows.append((c, f10, r3))
    xs = np.arange(3)
    pc = lambda v: 100 * np.expm1(v)
    for i, (c, f10, r3) in enumerate(rows):
        a2.bar(i - 0.18, pc(f10.mae_log), width=0.34, color="#bdbbb3", yerr=[[pc(f10.mae_log) - pc(f10.ci_lo)], [pc(f10.ci_hi) - pc(f10.mae_log)]],
               capsize=2, error_kw={"elinewidth": 0.7}, label="Estimate on day 10" if i == 0 else None)
        a2.bar(i + 0.18, pc(r3.male), width=0.34, color=CC[c], yerr=[[pc(r3.male) - pc(r3.lo)], [pc(r3.hi) - pc(r3.male)]],
               capsize=2, error_kw={"elinewidth": 0.7}, label="Estimate when production slows" if i == 0 else None)
    a2.set_xticks(xs)
    a2.set_xticklabels([f"{CNAME[r[0]]}\n({r[2].saved_med:.0f} d earlier)" for r in rows], fontsize=6.2)
    a2.text(0.98, 0.98, "held-out laboratories,\n95% confidence intervals", transform=a2.transAxes, ha="right", va="top", fontsize=5.4, color=MUTED)
    a2.set_ylabel("Typical deviation from the final BMP (%)\n= exp(mean absolute log error) − 1", fontsize=6.4)
    a2.set_ylim(0, 24)
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple
    hs = [Patch(color="#bdbbb3"), tuple(Patch(color=CC[r[0]]) for r in rows)]
    a2.legend(hs, ["Estimate on day 10", "Estimate when production slows"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
              frameon=False, fontsize=6.0, loc="upper left")
    style(a2)
    fig.tight_layout()
    save(fig, "Graphical_abstract", dpi=400)


if __name__ == "__main__":
    fig_workflow()
    fig_fixed()
    fig_kinetic()
    fig_external()
    fig_s_heatmaps()
    fig_s1()
    graphical_abstract()
    print(sorted(p.name for p in FIG.iterdir()))
