"""Supplementary tables added in the revision, and additions to Tables S3 and S9.

Writes manuscript/supplementary_tables_new.tex (tab:data, tab:band, tab:decomp, tab:fo,
tab:rate, tab:ratechecks) and patches tab:s3 (bound multiplier, ordinary least squares)
and tab:s9 (completion factors of the rate-triggered estimate) in
manuscript/supplementary_tables.tex.

Run after r01-r10: python -I revision/code/r11_supp_tables.py
"""
import ast
import json
from pathlib import Path

import re
import numpy as np
import pandas as pd

from decimal import Decimal, ROUND_HALF_UP


def hu(x, nd):
    """Round half up (avoids half-even rounding of values ending in 5)."""
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "revision" / "outputs"
MS = ROOT / "revision" / "manuscript"
CN = {"readily": "Cellulose", "feed": "Animal feeds", "straw": "Wheat straw", "all": "All classes"}


def f3(x):
    if pd.isna(x):
        return ""
    s = f"{hu(x, 3):.3f}"
    if s == "-0.000":
        s = "0.000"
    return s.replace("-", "$-$")


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def f1(x):
    s = f"{hu(x, 1):.1f}"
    return "0.0" if s == "-0.0" else s.replace("-", "$-$")


def ci(r):
    return f"{f3(r['male'])} ({f3(r['lo'])}--{f3(r['hi'])})"


def table(label, caption, colspec, header, rows):
    return ("\\begin{table}[p]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\centering\\footnotesize\n"
            "\\begin{adjustbox}{max width=\\textwidth, max totalheight=0.88\\textheight}\n\\begin{tabular}{" + colspec + "}\n\\toprule\n" + header + "\\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n\\clearpage\n")



def ltable(label, caption, colspec, header, rows):
    """Multi-page table with repeated column headings."""
    cs = re.sub(r"\{[^}]*\}", "", colspec)
    n = sum(cs.count(x) for x in "lcrp")
    return ("{\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{" + colspec + "}\n\\caption{" + caption + "}\\label{" + label + "}\\\\\n"
            "\\toprule\n" + header + "\\\\\n\\midrule\n\\endfirsthead\n"
            "\\multicolumn{" + str(n) + "}{l}{\\textit{Table~\\ref{" + label + "} (continued)}}\\\\\n\\toprule\n" + header + "\\\\\n\\midrule\n\\endhead\n"
            "\\bottomrule\n\\endlastfoot\n" + "\n".join(rows) + "\n\\end{longtable}}\n\\clearpage\n")


def main():
    out = []
    # tab:data from the former main-text table
    t1 = (ROOT / "04_manuscript_v2" / "tables" / "table1.tex").read_text(encoding="utf-8")
    t1 = t1.replace("\\label{tab:data}", "\\label{tab:data}").replace("[!htbp]", "[p]")
    t1 = t1.replace("NmL~CH$_4$~g$^{-1}$~VS", "mL~CH$_4$~g$^{-1}$~VS")
    out.append(t1 + "\\clearpage\n")

    # tab:band
    b = pd.read_csv(O / "error_by_rate_band.csv")
    order = ["(0.0, 0.005]", "(0.005, 0.01]", "(0.01, 0.02]", "(0.02, 0.03]", "(0.03, 0.05]", "(0.05, 0.08]", "(0.08, inf]"]
    lab = ["$\\le$0.005", "0.005--0.01", "0.01--0.02", "0.02--0.03", "0.03--0.05", "0.05--0.08", "$>$0.08"]
    rows = []
    for cls in ("readily", "feed", "straw", "all"):
        rows.append("\\multicolumn{7}{l}{\\textit{" + CN[cls] + "}}\\\\")
        for o, l in zip(order, lab):
            x = b[(b.cls == cls) & (b.band == o)].set_index("method")
            if x.empty:
                continue
            r = x.iloc[0]
            rows.append(f"\\quad {l} & {int(r.n)} & {int(r.labs)} & {r.f_med:.3f} & {f3(x.loc['last','male'])} & "
                        f"{f3(x.loc['ratio','male'])} & {f3(x.loc['corrected','male'])}\\\\")
    out.append(table("tab:band", "Mean absolute log error of fixed-day estimates by the relative production rate $r_3$ on the test day (2016--2018, accepted conditions, leave-one-laboratory-out, test days 5--21 pooled). $n$: condition-days; Completion: median net SMP relative to the reference BMP.",
                     "lcccccc", "$r_3$ (d$^{-1}$) & $n$ & Labs & Completion & Last observed yield & Class-completion ratio & Corrected model", rows))

    # tab:decomp
    d = pd.read_csv(O / "error_decomposition.csv")
    rows = []
    for _, r in d.iterrows():
        coef = ast.literal_eval(r.coef.replace("np.float64(", "").replace(")", "").replace("(", "(")) if False else None
        txt = r.coef.replace("np.float64(", "").replace("))", ")")
        cc = eval(txt)
        st = cc.get("C(cls)[T.straw]", (np.nan, np.nan))
        ce = cc.get("C(cls)[T.readily]", (np.nan, np.nan))
        lr = cc.get("lr", (np.nan, np.nan))
        resp = {"ae1": "Class-completion ratio", "ae3": "Corrected model"}[r.response]
        model = r.model.split("~")[1].replace("C(day)", "day").replace("C(cls)", "class").replace("lr", "$\\ln r_3$").strip()
        rows.append((f"{resp} & {model} & {r.r2:.3f} & " + ("--" if np.isnan(st[0]) else f"{f3(st[0])} ({fp(st[1])})") + " & " + ("--" if np.isnan(ce[0]) else f"{f3(ce[0])} ({fp(ce[1])})") + " & " + ("--" if np.isnan(lr[0]) else f"{f3(lr[0])} ({fp(lr[1])})")) + "\\\\")
    out.append(table("tab:decomp", "Ordinary least-squares models of the absolute log error of fixed-day estimates (2016--2018, accepted conditions, test days 5--21) with standard errors clustered by laboratory. Coefficients (p value) for wheat straw and cellulose relative to the feeds and for $\\ln r_3$; test day entered as a categorical term.",
                     "llcccc", "Method & Terms & $R^2$ & Wheat straw & Cellulose & $\\ln r_3$", rows))

    # tab:fo
    fs = pd.read_csv(O / "first_order_window_summary.csv")
    TR = pd.read_csv(O / "iis_rate_trigger_lolo.csv")
    TR = TR[TR.status == "validated"]
    phi = pd.read_csv(O / "completion_factors_rate_trigger.csv", index_col=0)
    rows = []
    for _, r in fs.iterrows():
        rmed = TR[(TR.thr == r.thr) & (TR.cls == r.cls)].r_trig.median()
        rows.append(f"{r.thr:.2f} & {CN[r.cls]} & {int(r.n)} & {r.k_med:.2f} & {rmed:.4f} & {r.phi_pred_med:.3f} & {r.phi_obs_med:.3f} & {phi.loc[r.thr, r.cls]:.3f}\\\\")
    out.append(table("tab:fo", "Completion at the trigger predicted by Eq.~(8) of the main text with the $k$ and $r_3$ of each condition (median), observed fraction of the reference BMP at the trigger (median) and completion factor of the class (2016--2018, accepted conditions; $k$ could not be estimated for one cellulose condition). Medians of condition-level predictions differ from predictions at the median $k$ and $r_3$ (0.98 for the feeds and 0.88 for wheat straw at 0.03~d$^{-1}$).",
                     "llcccccc", "$\\theta$ (d$^{-1}$) & Class & $n$ & Median $k$ (d$^{-1}$) & Median $r_3$ at trigger (d$^{-1}$) & Predicted & Observed & Completion factor", rows))

    # tab:rate
    S = pd.read_csv(O / "iis_rate_trigger_summary.csv")
    sp = pd.read_csv(O / "phi_spread.csv")
    I = pd.read_csv(O / "il_rate_trigger_summary.csv")
    TT = pd.read_csv(O / "iis_rate_trigger_lolo.csv", dtype={"lab": str})
    IT = pd.read_csv(O / "il_rate_trigger.csv", dtype={"lab": str})

    # share within 10%: denominator = all eligible conditions (as in Table 2), no estimate = outside
    K = ["lab", "test", "material"]
    RI = pd.read_csv(ROOT / "03_outputs_v2" / "iis" / "iis_references.csv", dtype={"lab": str}).drop_duplicates(K)
    RI["cls"] = RI.material.map(TT.drop_duplicates("material").set_index("material").cls)
    RL = pd.read_csv(ROOT / "03_outputs_v2" / "il" / "il_references.csv", dtype={"lab": str}).drop_duplicates(K)
    RL["cls"] = RL.material.map(IT.drop_duplicates("material").set_index("material").cls)

    def w10(d, col, n_elig):
        r = d[col] / d.ystar
        return float(r.between(0.9, 1.1).sum() / n_elig)
    for i, r in S.iterrows():
        d = TT[(TT.status == r.status) & (TT.thr == r.thr)]
        e = RI[(RI.status == r.status) & RI.cls.notna()]
        if r.cls != "all":
            d = d[d.cls == r.cls]
            e = e[e.cls == r.cls]
        S.loc[i, "within10"] = w10(d, r.est, max(len(e), len(d)))
    isets = {"primary": (IT.status == "validated") & (IT["round"] == 1) & IT.eval_lab & IT.sync,
             "accepted_all": IT.status == "validated", "failing": IT.status == "outside_qc"}
    for i, r in I.iterrows():
        d = IT[isets[r.set] & (IT.thr == r.thr)]
        if r.set == "primary":
            e = IT[isets[r.set]].drop_duplicates(K)
        else:
            e = RL[(RL.status == ("validated" if r.set == "accepted_all" else "outside_qc")) & RL.cls.notna()]
        if not pd.isna(r.cls):
            d = d[d.cls == r.cls]
            e = e[e.cls == r.cls]
        I.loc[i, "within10"] = w10(d, r.est, max(len(e), len(d)))
    rows = ["\\multicolumn{9}{l}{\\textit{2016--2018, accepted conditions (leave-one-laboratory-out)}}\\\\"]
    for th in sorted(S.thr.unique()):
        for cls in ("readily", "feed", "straw", "all"):
            r = S[(S.status == "validated") & (S.est == "est_class") & (S.cls == cls) & (S.thr == th)].iloc[0]
            q = sp[(sp.thr == th) & (sp.cls == cls)]
            sdl = f"{q.sd_ln.iloc[0]:.3f}" if len(q) else ""
            rows.append(f"{th:.2f} & {CN[cls]} & {int(r.n)} & {ci(r)} & {f3(r.signed)} & {hu(r.within10, 2):.2f} & {hu(r.t_med, 1):.1f} & "
                        f"{f1(r.saved_med)} ({f1(r.saved_q25)}--{f1(r.saved_q75)}) & {sdl}\\\\")
        for est, nm in (("est_pooled", "Pooled factor"), ("y_trig", "Unadjusted yield")):
            r = S[(S.status == "validated") & (S.est == est) & (S.cls == "all") & (S.thr == th)].iloc[0]
            rows.append(f"{th:.2f} & {nm} & {int(r.n)} & {ci(r)} & {f3(r.signed)} & {hu(r.within10, 2):.2f} & & & \\\\")
    rows.append("\\midrule\n\\multicolumn{9}{l}{\\textit{2016--2018, failing the cellulose criteria}}\\\\")
    for th in sorted(S.thr.unique()):
        r = S[(S.status == "outside_qc") & (S.est == "est_class") & (S.cls == "all") & (S.thr == th)].iloc[0]
        rows.append(f"{th:.2f} & All classes & {int(r.n)} & {ci(r)} & {f3(r.signed)} & {hu(r.within10, 2):.2f} & {hu(r.t_med, 1):.1f} & {f1(r.saved_med)} ({f1(r.saved_q25)}--{f1(r.saved_q75)}) & \\\\")
    for st, nm in (("primary", "2023--2024, primary set"), ("accepted_all", "2023--2024, all accepted feed and straw conditions"),
                   ("failing", "2023--2024, failing the cellulose criteria")):
        rows.append("\\midrule\n\\multicolumn{9}{l}{\\textit{" + nm + " (factors from 2016--2018)}}\\\\")
        for th in sorted(I.thr.unique()):
            x = I[(I.set == st) & (I.thr == th) & (I.est == "est_class")]
            for _, r in x.iterrows():
                cls = "all" if pd.isna(r.cls) else r.cls
                dd = IT[isets[st] & (IT.thr == th)]
                if cls != "all":
                    dd = dd[dd.cls == cls]
                q1, q3 = dd.saved.quantile(0.25), dd.saved.quantile(0.75)
                rows.append(f"{th:.2f} & {CN[cls]} & {int(r.n)} & {ci(r)} & {f3(r.signed)} & {hu(r.within10, 2):.2f} & {hu(r.t_med, 1):.1f} & {f1(r.saved_med)} ({f1(q1)}--{f1(q3)}) & \\\\")
    out.append(ltable("tab:rate", "Rate-triggered estimates for all thresholds $\\theta$ (class completion factors unless stated). Within 10\\%: share of eligible conditions with $0.9\\le\\hat{B}/B_{\\mathrm{ref}}\\le 1.1$ (conditions without an estimate counted as outside the tolerance); Trigger: median day of estimation; Lead time: median (interquartile range) of the criterion day minus the day of estimation; SD: standard deviation of the log completion fraction $\\ln(Y(T_\\theta)/B_{\\mathrm{ref}})$.",
                     "llccccccc", "$\\theta$ (d$^{-1}$) & Class & $n$ & MALE (95\\% CI) & Signed & Within 10\\% & Trigger (d) & Lead time (d) & SD", rows))

    # tab:ratechecks
    C = pd.read_csv(O / "rate_trigger_checks.csv")
    M = json.load(open(O / "more_checks.json"))
    lag = pd.read_csv(O / "rate_trigger_by_lag.csv")
    spc = pd.read_csv(O / "rate_trigger_by_spacing.csv")
    mt = pd.read_csv(O / "matched_timing.csv")
    L = pd.read_csv(O / "training_size_summary.csv")
    ds0 = pd.read_csv(O / "dasilva_summary.csv")
    ds1 = pd.read_csv(O / "dasilva_summary_lag.csv")
    own = pd.read_csv(O / "own_laboratory_summary.csv", index_col=0).iloc[:, 0]
    ch = pd.read_csv(O / "earlier_tests_same_lab_summary.csv")
    rows = ["\\multicolumn{4}{l}{\\textit{Rule and reference ($\\theta$ = 0.02 / 0.03 d$^{-1}$)}}\\\\"]
    for chk in C.check.unique():
        x = C[C.check == chk].set_index("thr")
        rows.append(f"\\quad {chk[0].upper() + chk[1:].replace('%', chr(92) + '%')} & {int(x.n.iloc[0])} & {f3(x.loc[0.02,'male'])} & {f3(x.loc[0.03,'male'])}\\\\")
    r05 = pd.DataFrame(M["reference_0p5"]).set_index("thr")
    rows.append(f"\\quad Reference 0.5\\% net 3 d, factors calibrated on the 1\\% reference & {int(r05.n.iloc[0])} & {f3(r05.loc[0.02,'male_vs_0p5_unchanged'])} & {f3(r05.loc[0.03,'male_vs_0p5_unchanged'])}\\\\")
    rows.append(f"\\quad Deviation between the 0.5\\% and 1\\% references, same conditions & {int(r05.n.iloc[0])} & {f3(r05.loc[0.02,'rule_dev'])} & \\\\")
    fe = pd.DataFrame(M["factor_estimators"])
    for est, nm in (("geom", "geometric mean"), ("arith", "arithmetic mean"), ("median", "median"), ("geom_labw", "laboratory-weighted geometric mean")):
        x = fe[fe.estimator == est].set_index("thr")
        rows.append(f"\\quad Completion factor, {nm} & 206 & {f3(x.loc[0.02,'male'])} & {f3(x.loc[0.03,'male'])}\\\\")
    rows.append("\\multicolumn{4}{l}{\\textit{Curve properties}}\\\\")
    for g in lag.lag.unique():
        x = lag[lag.lag == g].set_index("thr")
        rows.append(f"\\quad Lag phase {g.replace('<=', '$\\le$').replace('>', '$>$').replace('-', '--')} & {int(x.n.iloc[0])} & {f3(x.loc[0.02,'male'])} & {f3(x.loc[0.03,'male'])}\\\\")
    for g in spc.band.unique():
        x = spc[spc.band == g].set_index("thr")
        rows.append(f"\\quad Median measurement interval {g.replace('<=', '$\\le$').replace('>', '$>$').replace('-', '--')} (unweighted mean) & {int(x.loc[0.02,'n'])}/{int(x.loc[0.03,'n'])} & {f3(x.loc[0.02,'mae'])} & {f3(x.loc[0.03,'mae'])}\\\\")
    ra = pd.DataFrame(M["renewed_acceleration"]).set_index("thr")
    rows.append(f"\\quad Renewed acceleration above 1.5$\\theta$ after the trigger (conditions) & 206 & {int(ra.loc[0.02,'renewed'])} & {int(ra.loc[0.03,'renewed'])}\\\\")
    rows.append("\\multicolumn{4}{l}{\\textit{Estimates at the trigger time of each condition and on the class median day}}\\\\")
    for mth in mt.method.unique():
        x = mt[mt.method == mth].set_index("thr")
        rows.append(f"\\quad {mth.capitalize()} & 206 & {f3(x.loc[0.02,'male'])} & {f3(x.loc[0.03,'male'])}\\\\")
    rows.append("\\multicolumn{4}{l}{\\textit{Tests failing the cellulose criteria, by reason}}\\\\")
    fr = pd.DataFrame(M["failing_by_reason"])
    for rs in fr.reason.unique():
        x = fr[fr.reason == rs].set_index("thr")
        rows.append(f"\\quad {(rs[0].upper() + rs[1:]).replace('%', chr(92) + '%').replace('>', '$>$')} & {int(x.n.iloc[0])} & {f3(x.loc[0.02,'male'])} & {f3(x.loc[0.03,'male'])}\\\\")
    rows.append("\\multicolumn{4}{l}{\\textit{Calibration data (median over 200 subsets; day-10 class-completion ratio / rate-triggered, $\\theta$ = 0.03)}}\\\\")
    for n in sorted(L.n_train.unique()):
        a = L[(L.kind == "ratio_day10") & (L.n_train == n)].iloc[0]
        b_ = L[(L.kind == "rate3") & (L.n_train == n)].iloc[0]
        rows.append(f"\\quad {n} calibration laborator{'y' if n == 1 else 'ies'} & & {f3(a.male_med)} ({f3(a.q10)}--{f3(a.q90)}) & {f3(b_.male_med)} ({f3(b_.q10)}--{f3(b_.q90)})\\\\")
    o_ = eval(own["own"].replace("np.float64(", "").replace(")", ""))
    x_ = eval(own["other"].replace("np.float64(", "").replace(")", ""))
    rows.append(f"\\quad Other accepted tests of the same laboratory / other laboratories, day-10 ratio & {o_['n']} & {f3(o_['male'])} & {f3(x_['male'])}\\\\")
    for _, r in ch.iterrows():
        a = eval(r.own.replace("np.float64(", "").replace(")", ""))
        b_ = eval(r.other.replace("np.float64(", "").replace(")", ""))
        nm = {"ratio_day10": "day-10 ratio", "rate_0.03": "rate-triggered, $\\theta$ = 0.03"}[r.kind]
        rows.append(f"\\quad First-round tests of the same laboratory / other laboratories, {nm} & {a['n']} & {f3(a['male'])} & {f3(b_['male'])}\\\\")
    TC = json.load(open(O / "transfer_checks.json"))
    rows.append("\\multicolumn{4}{l}{\\textit{Transfer and reference (columns: $\\theta$ = 0.02 / 0.03 unless stated)}}\\\\")
    lo = {r["kind"]: r for r in TC["leave_one_feed_out"]}
    rows.append(f"\\quad Each feed estimated from the other two feeds, rate-triggered & {lo['rate 0.02']['lomo']['n']} & {f3(lo['rate 0.02']['lomo']['male'])} & {f3(lo['rate 0.03']['lomo']['male'])}\\\\")
    rows.append(f"\\quad Each feed estimated from all feeds, rate-triggered & {lo['rate 0.02']['all_feeds']['n']} & {f3(lo['rate 0.02']['all_feeds']['male'])} & {f3(lo['rate 0.03']['all_feeds']['male'])}\\\\")
    rows.append(f"\\quad Day-10 class-completion ratio, other two feeds / all feeds & {lo['ratio day 10']['lomo']['n']} & {f3(lo['ratio day 10']['lomo']['male'])} & {f3(lo['ratio day 10']['all_feeds']['male'])}\\\\")
    rl = {r["thr"]: r for r in TC["reference_last_measurement"]}
    rows.append(f"\\quad Reference at the last measurement, factors unchanged & 206 & {f3(rl[0.02]['unchanged']['male'])} & {f3(rl[0.03]['unchanged']['male'])}\\\\")
    rows.append(f"\\quad Reference at the last measurement, factors refitted & 206 & {f3(rl[0.02]['refit']['male'])} & {f3(rl[0.03]['refit']['male'])}\\\\")
    si = {r["thr"]: r for r in TC["status_independent"]}
    for key, nm in (("all_complete", "All complete conditions, any cellulose status"), ("cel_ratio_ge_0p9", "Tests with day-10 cellulose ratio $\\ge$ 0.9"), ("cel_ratio_lt_0p9", "Tests with day-10 cellulose ratio $<$ 0.9")):
        rows.append(f"\\quad {nm} & {si[0.02][key]['n']} & {f3(si[0.02][key]['male'])} & {f3(si[0.03][key]['male'])}\\\\")
    for r in TC["matched_by_class"]:
        pass
    mb = {(r["thr"], r["cls"]): r for r in TC["matched_by_class"]}
    for th_, cls in [(t_, c_) for t_ in (0.02, 0.03) for c_ in ("readily", "feed", "straw")]:
        rows.append(f"\\quad {CN[cls]}: rate-triggered / time-indexed ratio at the trigger, $\\theta$ = {th_:.2f} & {mb[(th_, cls)]['rate']['n']} & {f3(mb[(th_, cls)]['rate']['male'])} & {f3(mb[(th_, cls)]['ratio_at']['male'])}\\\\")
    for r in TC["fixed_day_by_lag"]:
        g = r["lag"].replace("<=", "$\\le$").replace(">", "$>$")
        rows.append(f"\\quad Lag phase {g.replace('-', '--')}: corrected model / class-completion ratio on day 10 & {r['day10_corrected']['n']} & {f3(r['day10_corrected']['male'])} & {f3(r['day10_ratio']['male'])}\\\\")
    rows.append("\\multicolumn{4}{l}{\\textit{Cellulose adjustment minus class-completion ratio, day 10 (columns: difference and 95\\% CI)}}\\\\")
    for r in TC["cellulose_adjustment_by_class"]:
        st_ = {"validated": "accepted", "outside_qc": "failing"}[r["status"]]
        rows.append(f"\\quad {CN[r['cls']]}, {st_} conditions & {r['n']} & {f3(r['diff'])} & ({f3(r['lo'])} to {f3(r['hi'])})\\\\")
    rows.append("\\multicolumn{4}{l}{\\textit{First-order fit with threshold-time rule (2016--2018 accepted / 2023--2024 primary set)}}\\\\")
    for nm, dd in (("after the lag end", ds1), ("whole curve", ds0)):
        a = dd[(dd.data == "iis") & (dd.status == "validated") & (dd.cls == "all")].iloc[0]
        b_ = dd[(dd.data == "il_primary") & (dd.status == "validated") & (dd.cls == "all")].iloc[0]
        rows.append(f"\\quad Fit {nm} & {int(a.n)} / {int(b_.n)} & {f3(a.male)} & {f3(b_.male)}\\\\")
    out.append(ltable("tab:ratechecks", "Checks of the rate-triggered estimate (MALE; 2016--2018 accepted conditions unless indicated). Columns: $\\theta$ = 0.02 and 0.03~d$^{-1}$; calibration block, day-10 class-completion ratio and rate-triggered estimate (10th--90th percentiles over subsets); cellulose-adjustment rows, difference and 95\\% CI; last block, 2016--2018 and 2023--2024.",
                     "p{9.5cm}ccc", "Check & $n$ & First value & Second value", rows))
    (MS / "supplementary_tables_new.tex").write_text("\n".join(out), encoding="utf-8")

    # patch tab:s3 and tab:s9
    st = (MS / "supplementary_tables.tex").read_text(encoding="utf-8")
    ms = pd.read_csv(O / "model_settings_day10.csv")
    add = []
    for _, r in ms.iterrows():
        if r.reg == "ridge" and r.mult != 1.1:
            add.append(f"Upper bound multiplier {r.mult:g} in place of 1.1 (bound active in {hu(100 * r.at_bound, 0):.0f}\\% of fits) & 26 &  & {f3(r.locked_male)} ({f3(r.locked_lo)}--{f3(r.locked_hi)}) & \\\\")
        if r.reg == "ols":
            add.append(f"Ordinary least squares in place of the ridge regression & 26 &  & {f3(r.locked_male)} ({f3(r.locked_lo)}--{f3(r.locked_hi)}) & \\\\")
    anchor = "Fully nested penalty selection & 26 &  & 0.082 & \\\\"
    if "Upper bound multiplier" not in st:
        st = st.replace(anchor, anchor + "\n" + "\n".join(add))
    phi = pd.read_csv(O / "completion_factors_rate_trigger.csv", index_col=0)
    old9 = "Wheat straw & 0.377 & 0.493 & 0.631 & 0.762 & 0.906\\\\\n\\bottomrule\n\\end{tabular}}"
    if "Completion factors of the rate-triggered" not in st:
        extra = ["\\midrule", "\\multicolumn{6}{l}{\\textit{Completion factors of the rate-triggered estimate, $\\phi_c(\\theta)$}}\\\\",
                 "Class & $\\theta$ = 0.01 & 0.02 & 0.03 & 0.04 & 0.05\\\\"]
        for cls, nm in (("readily", "Microcrystalline cellulose"), ("feed", "Animal feeds"), ("straw", "Wheat straw"), ("pooled", "All classes (pooled)")):
            extra.append(nm + " & " + " & ".join(f"{phi.loc[t, cls]:.3f}" for t in phi.index) + "\\\\")
        st = st.replace(old9, old9.replace("\\\\\n\\bottomrule", "\\\\\n" + "\n".join(extra) + "\n\\bottomrule"))
        st = st.replace("Values between the listed days are interpolated linearly.}",
                        "Values between the listed days are interpolated linearly. Lower block: completion factors of the rate-triggered estimate (geometric mean fraction of the reference BMP reached at the trigger, all accepted 2016--2018 conditions).}")
    st = st.replace("NmL", "mL").replace("Cellulose-adjusted ratio", "Cellulose-adjusted class-completion ratio")
    (MS / "supplementary_tables.tex").write_text(st, encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
