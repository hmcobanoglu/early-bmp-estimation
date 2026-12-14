"""Kinetic progress of the methane production curve and early-estimate error.

1. Relative production rate over the last 3 d, r3 = (Y(t) - Y(t-3)) / (3 Y(t)),
   attached to the fixed-day estimates of the leave-one-laboratory-out analysis.
2. Rate-triggered estimate: the first time at which r3 falls below a threshold
   (after the maximum production rate, with net production still positive), with the yield divided by the completion
   factor phi = geometric mean of Y/B_ref at the trigger in training laboratories
   (per substrate class, and pooled over classes).
3. First-order interpretation: for S = B[1 - exp(-k t)], S/B = k / (k + r).

Run: python -I revision/code/r01_kinetic_progress.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
from bmp_early import cases as C          # noqa: E402

OUT = ROOT / "revision" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
THR = (0.01, 0.02, 0.03, 0.04, 0.05)
WIN = 3.0
TGRID = np.arange(3.0, 60.01, 0.5)
RBINS = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, np.inf]


def r3(tt, yy, win=WIN):
    """Mean daily net production over the last `win` days relative to the yield."""
    if len(tt) < 3 or not (yy[-1] > 0) or tt[-1] < win:
        return np.nan
    t = tt[-1]
    y0 = np.interp(t - win, tt, yy)
    return (yy[-1] - y0) / win / yy[-1]


def past_peak(tt, yy):
    """True when the highest interval production rate is not the latest interval."""
    if len(tt) < 3:
        return False
    dt = np.diff(tt)
    r = np.diff(yy) / np.where(dt > 0, dt, np.nan)
    return int(np.nanargmax(r)) < len(r) - 1


def triggers(bottles, keys):
    """First trigger time and yield for each threshold, causal truncation. t_trig is the
    last substrate observation used; t_avail the first grid time (0.5 d) at which all
    substrate and blank records needed for the value were available."""
    keyed = {k: d for k, d in bottles.groupby(["lab", "test", "material"])}
    rows = []
    for key in keys:
        b = keyed.get(key)
        if b is None:
            continue
        done = {}
        last = None
        for t in TGRID:
            tt, yy = C.case_curve(b, t)
            if len(tt) < 3 or tt[-1] == last:
                continue
            last = tt[-1]
            if not past_peak(tt, yy):
                continue
            rr = r3(tt, yy)
            if not np.isfinite(rr):
                continue
            for th in THR:
                if th not in done and 0 < rr < th:
                    done[th] = (tt[-1], yy[-1], rr, t)
            if len(done) == len(THR):
                break
        for th, (tl, y, rr, ta) in done.items():
            rows.append(dict(lab=key[0], test=key[1], material=key[2], thr=th,
                             t_trig=tl, t_avail=ta, y_trig=y, r_trig=rr))
    return pd.DataFrame(rows)


def gmean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def lab_male(d, col):
    d = d[np.isfinite(d[col]) & (d[col] > 0)]
    e = np.abs(np.log(d[col] / d.ystar))
    per = e.groupby(d.lab).mean()
    return per


def boot(per, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    v = per.to_numpy()
    if len(v) < 3:
        return np.nan, np.nan
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fo_k(tt, yy, tstar):
    """Lag-adjusted first-order fit to the full curve up to the criterion day; k."""
    sel = tt <= tstar
    tt, yy = tt[sel], yy[sel]
    if len(tt) < 5:
        return np.nan
    dt = np.diff(tt)
    r = np.diff(yy) / np.where(dt > 0, dt, np.nan)
    j = int(np.nanargmax(r))
    tau, ytau = tt[j], yy[j]
    x, y = tt[tt >= tau] - tau, yy[tt >= tau]
    if len(x) < 4:
        return np.nan
    try:
        s = least_squares(lambda p: ytau + p[0] * (1 - np.exp(-p[1] * x)) - y,
                          x0=[max(yy[-1] - ytau, 1), 0.2], bounds=([0, 0.005], [5000, 3]))
    except Exception:
        return np.nan
    return float(s.x[1]) if s.success else np.nan


def main():
    df, curves = pickle.load(open(ROOT / "03_outputs_v2" / "iis" / "iis_cases.pkl", "rb"))
    pr = pd.read_csv(ROOT / "03_outputs_v2" / "iis" / "iis_lolo_predictions.csv")
    df["lab"] = df.lab.astype(str)
    pr["lab"] = pr.lab.astype(str)
    df["r3"] = [r3(a, b) for a, b in zip(df.tt, df.yy)]
    m = pr.merge(df[["lab", "test", "material", "day", "r3"]], on=["lab", "test", "material", "day"])
    m["f"] = m.y_t / m.ystar
    m.to_csv(OUT / "iis_fixedday_with_r3.csv", index=False)

    # ---- 1. error by relative-rate band (accepted conditions, all days pooled)
    v = m[m.status == "validated"].copy()
    v["band"] = pd.cut(v.r3, RBINS, right=True)
    rows = []
    for (band, cls), d in v.groupby(["band", "cls"], observed=True):
        for col, name in (("P0", "last"), ("P1", "ratio"), ("locked", "corrected")):
            per = lab_male(d, col)
            lo, hi = boot(per)
            rows.append(dict(band=str(band), cls=cls, method=name, n=len(d), labs=per.size,
                             male=per.mean(), lo=lo, hi=hi, f_med=d.f.median(),
                             f_q10=d.f.quantile(0.1), f_q90=d.f.quantile(0.9)))
    for band, d in v.groupby("band", observed=True):
        for col, name in (("P0", "last"), ("P1", "ratio"), ("locked", "corrected")):
            per = lab_male(d, col)
            lo, hi = boot(per)
            rows.append(dict(band=str(band), cls="all", method=name, n=len(d), labs=per.size,
                             male=per.mean(), lo=lo, hi=hi, f_med=d.f.median(),
                             f_q10=d.f.quantile(0.1), f_q90=d.f.quantile(0.9)))
    pd.DataFrame(rows).to_csv(OUT / "error_by_rate_band.csv", index=False)
    # share of the between-class difference explained: day-10 r3 by class
    d10 = v[v.day == 10]
    d10.groupby("cls").r3.describe().to_csv(OUT / "r3_day10_by_class.csv")

    # ---- 2. rate-triggered estimates (IIS)
    bottles = pd.read_csv(C.PROC / "iis_bottle_curves.csv")
    bottles["lab"] = bottles.lab.astype(str)
    ref = m.drop_duplicates(["lab", "test", "material"])[
        ["lab", "test", "material", "cls", "ystar", "tstar", "status"]]
    ref = ref[ref.status.isin(["validated", "outside_qc"])]
    keys = list(ref[["lab", "test", "material"]].itertuples(index=False, name=None))
    trg = triggers(bottles, keys).merge(ref, on=["lab", "test", "material"])
    trg["f"] = trg.y_trig / trg.ystar
    acc = trg[trg.status == "validated"]
    out = []
    for th, d in trg.groupby("thr"):
        a = acc[acc.thr == th]
        for lab in d.lab.unique():
            tr = a[a.lab != lab]
            phic = tr.groupby("cls").f.apply(gmean)
            phip = gmean(tr.f)
            te = d[d.lab == lab].copy()
            te["phi_c"] = te.cls.map(phic)
            te["est_class"] = te.y_trig / te.phi_c
            te["est_pooled"] = te.y_trig / phip
            out.append(te)
    T = pd.concat(out, ignore_index=True)
    T["saved"] = T.tstar - T.t_avail
    T.to_csv(OUT / "iis_rate_trigger_lolo.csv", index=False)
    summ = []
    for (status, th), d in T.groupby(["status", "thr"]):
        n_elig = int((ref.status == status).sum())
        for col in ("y_trig", "est_pooled", "est_class"):
            per = lab_male(d, col)
            lo, hi = boot(per)
            e = np.log(d[col] / d.ystar)
            summ.append(dict(status=status, thr=th, est=col, cls="all", n=len(d), n_eligible=n_elig,
                             labs=per.size, male=per.mean(), lo=lo, hi=hi,
                             signed=e.groupby(d.lab).mean().mean(),
                             within10=float((np.abs(e) <= np.log(1.1)).mean()),
                             p90=float(np.quantile(np.abs(e), 0.9)),
                             t_med=d.t_avail.median(), saved_med=d.saved.median(),
                             saved_q25=d.saved.quantile(0.25), saved_q75=d.saved.quantile(0.75),
                             tstar_med=d.tstar.median()))
        for cls, dc in d.groupby("cls"):
            per = lab_male(dc, "est_class")
            lo, hi = boot(per)
            e = np.log(dc.est_class / dc.ystar)
            summ.append(dict(status=status, thr=th, est="est_class", cls=cls, n=len(dc),
                             labs=per.size, male=per.mean(), lo=lo, hi=hi,
                             signed=e.groupby(dc.lab).mean().mean(),
                             within10=float((np.abs(e) <= np.log(1.1)).mean()),
                             p90=float(np.quantile(np.abs(e), 0.9)),
                             t_med=dc.t_avail.median(), saved_med=dc.saved.median(),
                             saved_q25=dc.saved.quantile(0.25), saved_q75=dc.saved.quantile(0.75),
                             tstar_med=dc.tstar.median(), phi_med=dc.phi_c.median()))
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "iis_rate_trigger_summary.csv", index=False)

    # completion factors from all accepted IIS conditions (for application and the table)
    phi_all = acc.groupby(["thr", "cls"]).f.apply(gmean).unstack()
    phi_all["pooled"] = acc.groupby("thr").f.apply(gmean)
    phi_all.to_csv(OUT / "completion_factors_rate_trigger.csv")

    # ---- 3. first-order k from full curves and the implied factor k/(k+r)
    ks = []
    for _, r in ref[ref.status == "validated"].iterrows():
        tt, yy = curves[(r.lab, r.test, r.material)] if (r.lab, r.test, r.material) in curves else \
            curves[(int(r.lab) if r.lab.isdigit() else r.lab, r.test, r.material)]
        ks.append(dict(lab=r.lab, test=r.test, material=r.material, cls=r.cls, k=fo_k(tt, yy, r.tstar)))
    K = pd.DataFrame(ks)
    K.to_csv(OUT / "first_order_k_full_curves.csv", index=False)
    kmed = K.groupby("cls").k.median()
    imp = []
    for th in THR:
        for cls, k in kmed.items():
            imp.append(dict(thr=th, cls=cls, k_med=k, phi_first_order=k / (k + th),
                            phi_empirical=phi_all.loc[th, cls]))
    pd.DataFrame(imp).to_csv(OUT / "phi_first_order_vs_empirical.csv", index=False)

    # ---- console summary
    print(S[(S.status == "validated") & (S.cls == "all")][
        ["thr", "est", "n", "labs", "male", "lo", "hi", "within10", "saved_med"]].round(3).to_string())
    print(S[(S.status == "validated") & (S.cls != "all")][
        ["thr", "cls", "n", "male", "within10", "p90", "t_med", "saved_med", "tstar_med", "phi_med"]].round(3).to_string())
    print(S[(S.status == "outside_qc") & (S.cls == "all")][
        ["thr", "est", "n", "n_eligible", "labs", "male", "signed", "within10", "saved_med"]].round(3).to_string())
    print(kmed.round(3))
    print(pd.DataFrame(imp).round(3).to_string())


if __name__ == "__main__":
    main()
