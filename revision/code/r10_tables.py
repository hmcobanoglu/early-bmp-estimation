"""Main-text tables of the revised manuscript.

Table 1: estimation methods (static text).
Table 2: day-10 fixed-day errors and rate-triggered / threshold-time estimates, all
computed here from the condition-level outputs (laboratory-weighted MALE, 95% CI from
2000 laboratory bootstrap resamples, SD of laboratory means, signed error, share within
10%, median lead time).

Run after r01-r03: python -I revision/code/r10_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from decimal import Decimal, ROUND_HALF_UP


def hu(x, nd):
    """Round half up (avoids half-even rounding of values ending in 5)."""
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "revision" / "outputs"
TAB = ROOT / "revision" / "manuscript" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
R = ROOT / "03_outputs_v2"


def stats(d, col, n_elig):
    d = d[np.isfinite(d[col]) & (d[col] > 0)]
    e = np.log(d[col] / d.ystar)
    per = e.abs().groupby(d.lab).mean()
    rng = np.random.default_rng(1)
    v = per.to_numpy()
    bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return dict(labs=per.size, n=len(d), male=per.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                sd=per.std(ddof=1), signed=e.groupby(d.lab).mean().mean(),
                w10=int(((d[col] / d.ystar).between(0.9, 1.1)).sum()), n_elig=n_elig)


def fmt(x, nd=3):
    s = f"{hu(x, nd):.{nd}f}"
    if s in ("-0.000", "-0.0"):
        s = s[1:]
    return s.replace("-", "$-$")


def row(name, st, lead=""):
    return (f"{name} & {st['labs']} & {st['n']} & {fmt(st['male'])} ({fmt(st['lo'])}--{fmt(st['hi'])}) & "
            f"{fmt(st['sd'])} & {fmt(st['signed'])} & {st['w10']}/{st['n_elig']} & {lead}\\\\")


def lead(d, col="saved"):
    return f"{hu(d[col].median(), 1):.1f} ({hu(d[col].quantile(0.25), 1):.1f}--{hu(d[col].quantile(0.75), 1):.1f})"


def main():
    pr = pd.read_csv(R / "iis" / "iis_lolo_predictions.csv", dtype={"lab": str})
    il = pd.read_csv(R / "il" / "il_predictions.csv", dtype={"lab": str})
    tr = pd.read_csv(O / "iis_rate_trigger_lolo.csv", dtype={"lab": str})
    itr = pd.read_csv(O / "il_rate_trigger.csv", dtype={"lab": str})
    ds = pd.read_csv(O / "iis_dasilva_lag.csv", dtype={"lab": str})
    ids = pd.read_csv(O / "il_dasilva_lag.csv", dtype={"lab": str})
    meths = [("P0", "Last observed net yield"), ("P1", "Class-completion ratio"),
             ("C1", "Cellulose-adjusted class-completion ratio"), ("P2", "Lag-adjusted first-order fit"),
             ("locked", "Residual-corrected first-order model")]
    lines, out = [], {}
    d10 = pr[pr.day == 10]
    sets = [("2016--2018, accepted conditions, day 10", d10[d10.status == "validated"]),
            ("2016--2018, failing the cellulose criteria, day 10", d10[d10.status == "outside_qc"])]
    prim = il[(il.day == 10) & (il.status == "validated") & (il.base != "Cellulose") & (il["round"] == 1)
              & il.lab.str.startswith("E") & il.sync]
    sets.append(("2023--2024, primary set, day 10 (methods fixed on 2016--2018)", prim))
    lines.append(r"\multicolumn{8}{l}{\textit{(a) Fixed-day estimates}}\\")
    for title, d in sets:
        lines.append(r"\multicolumn{8}{l}{" + title + r"}\\")
        n_el = len(d)
        ld = d.drop_duplicates(["lab", "test", "material"]).assign(saved=lambda x: x.tstar - 10)
        for col, name in meths:
            st = stats(d, col, n_el)
            out[f"{title}|{col}"] = st
            lines.append(row(r"\quad " + name, st, lead(ld) if col == "P0" else ""))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\textit{(b) Estimates at a test-specific time}}\\")
    acc = tr[tr.status == "validated"]
    fail = tr[tr.status == "outside_qc"]
    n_acc = int((d10.status == "validated").sum())
    n_fail = int((d10.status == "outside_qc").sum())
    blocks = [("2016--2018, accepted conditions", acc, ds[ds.status == "validated"], n_acc, (0.02, 0.03, 0.05)),
              ("2016--2018, failing the cellulose criteria", fail, None, n_fail, (0.02, 0.03))]
    ip = itr[(itr.status == "validated") & (itr["round"] == 1) & itr.eval_lab & itr.sync]
    idp = ids[(ids.status == "validated") & (ids["round"] == 1) & ids.eval_lab & ids.sync]
    blocks.append(("2023--2024, primary set (completion factors from 2016--2018)", ip, idp, 16, (0.02, 0.03)))
    for title, d, dsv, n_el, ths in blocks:
        lines.append(r"\multicolumn{8}{l}{" + title + r"}\\")
        for th in ths:
            x = d[d.thr == th]
            st = stats(x, "est_class", n_el)
            out[f"{title}|rate{th}"] = st
            lines.append(row(r"\quad Rate-triggered estimate, $\theta$ = " + f"{th:.2f}" + r"~d$^{-1}$", st, lead(x)))
        if dsv is not None:
            x = dsv.assign(saved=lambda z: z.tstar - z.t_avail)
            st = stats(x, "est", n_el)
            out[f"{title}|dasilva"] = st
            lines.append(row(r"\quad First-order fit, threshold-time rule", st, lead(x)))
    body = "\n".join(lines)
    tex = r"""\begin{table}[!htbp]
\caption{Errors of early BMP estimates in laboratories excluded from calibration. (a) Fixed-day estimates on day 10. (b) Rate-triggered estimates (class completion factors) and the first-order fit with the threshold-time rule of \citet{dasilva2018}. MALE, laboratory-weighted mean absolute log error (95\% bootstrap CI over laboratories); SD, standard deviation of laboratory MALE; Signed, mean $\ln(\hat{B}/B_{\mathrm{ref}})$; Within 10\%, out of all eligible conditions; Lead time, median (interquartile range) days before the criterion day, the same for all fixed-day methods. One accepted test with blanks measured only at the start and end had no fixed-day estimate. Paired comparisons in Table~\ref{S-tab:s6}.}
\label{tab:error}
\centering\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Method & Labs & Conditions & MALE (95\% CI) & SD & Signed & Within 10\% & Lead time (d)\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    tex = tex.replace(r"\caption{", r"\caption{\re{", 1).replace(r"Table~\ref{S-tab:s6}.}", r"Table~\ref{S-tab:s6}.}}", 1)
    (TAB / "table2.tex").write_text(tex, encoding="utf-8")
    json.dump(out, open(O / "table2_values.json", "w"), indent=1, default=float)

    t1 = r"""\begin{table}[!htbp]
\caption{\ra{Early estimation methods. $Y_t$, net SMP at the latest point $t_\ell$ up to day $t$; $B_{\mathrm{ref}}$, reference BMP; $r_3$, Eq.~(\ref{eq:r3}). The corrected model falls back to the class-completion ratio and then to $Y_t$.}}
\label{tab:methods}
\centering\footnotesize
\begin{RA}
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{3.4cm}p{4.4cm}p{4.6cm}p{3.6cm}}
\toprule
Method & Information used on the day of estimation & Calibration information & Estimate\\
\midrule
\multicolumn{4}{l}{\textit{Fixed-day methods (test days 5--21, fixed before the 2023--2024 analysis)}}\\
Last observed net yield & $Y_t$ & None & $Y_t$\\
Class-completion ratio & $Y_t$, $t_\ell$, substrate class & Mean completion curve $\bar{f}_c(t)$ of accepted conditions of the class, Eq.~(\ref{eq:ratio}) & $Y_t/\bar{f}_c(t_\ell)$\\
Lag-adjusted first-order fit & Truncated curve after the lag end, class & Upper bound of the asymptote for the class, Eq.~(\ref{eq:bound}) & Fitted asymptote $S(\tau)+\hat{A}$, Eq.~(\ref{eq:fo})\\
Residual-corrected first-order model & Truncated curve, ISR, criterion indicator, day-$t$ cellulose yield, class & Ridge coefficients for the log ratio of $B_{\mathrm{ref}}$ to the first-order estimate, Eq.~(\ref{eq:ridge}) & Corrected first-order estimate\\
Cellulose-adjusted class-completion ratio & $Y_t$, $t_\ell$, class, day-$t$ cellulose yield of the same test & Completion curve, mean cellulose yield of accepted tests, exponent $\gamma$, Eq.~(\ref{eq:cel}) & Class-completion estimate adjusted by the cellulose ratio\\
\midrule
\multicolumn{4}{l}{\textit{Estimates at a test-specific time (exploratory)}}\\
Rate-triggered estimate & Net yield at the first evaluation time with $0<r_3<\theta$ after the highest interval rate (Section 2.6), class & Completion factor $\phi_c(\theta)$ of the class, Eq.~(\ref{eq:rate}) & $Y(T_\theta)/\phi_c(\theta)$\\
First-order fit with threshold-time rule & Truncated curve after the lag end & None & Asymptote at $t-\tau\ge 1.892\,k^{-0.908}$ \citep{dasilva2018}\\
\bottomrule
\end{tabular}}
\end{RA}
\end{table}
"""
    (TAB / "table1.tex").write_text(t1, encoding="utf-8")
    for k, v in out.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
