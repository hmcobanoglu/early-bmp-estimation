"""Further checks of the rate-triggered estimate (2016-2018, accepted conditions).

1. Matched timing: at the trigger time of each condition, the class-completion ratio
   (time-indexed completion curve) and the unadjusted yield, against the rate-indexed
   completion factor. A fixed-day schedule with the class median trigger day as
   estimation day is evaluated as well.
2. Contributions of test day, substrate class and relative rate to the absolute log
   error of the fixed-day estimates (OLS with laboratory-clustered standard errors).
3. Earlier tests of the same laboratory: completion curves and factors from the
   laboratory's accepted tests of the 2016 round applied to its 2018 round.
4. Lag phase: errors of the rate-triggered estimate by lag duration of the curve.
5. First-order check with the 3 d window: S/B = 1 / (1 + r w / (exp(k w) - 1)), k of
   each condition from the full curve; predicted against observed completion at the
   trigger, both relative to the reference.

Run after r01: python -I revision/code/r07_timing_and_mechanism.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp_early import cases as CS              # noqa: E402
from bmp_early import pipeline as P            # noqa: E402
import r01_kinetic_progress as K               # noqa: E402
from r02_transfer_and_data_needs import fbar_from, ratio  # noqa: E402

OUT = ROOT / "revision" / "outputs"


def male(d, col):
    d = d[np.isfinite(d[col]) & (d[col] > 0)]
    per = np.abs(np.log(d[col] / d.ystar)).groupby(d.lab).mean()
    lo, hi = K.boot(per)
    return dict(n=len(d), labs=per.size, male=per.mean(), lo=lo, hi=hi)


def main():
    df, curves = pickle.load(open(ROOT / "03_outputs_v2" / "iis" / "iis_cases.pkl", "rb"))
    df["lab_key"] = df.lab
    df["lab"] = df.lab.astype(str)
    conds = df[(df.status == "validated")].drop_duplicates(["lab", "test", "material"])
    trg = pd.read_csv(OUT / "iis_rate_trigger_lolo.csv")
    trg["lab"] = trg.lab.astype(str)
    trg = trg[trg.status == "validated"].merge(conds[["lab", "test", "material", "lab_key"]],
                                                 on=["lab", "test", "material"])
    bot = pd.read_csv(CS.PROC / "iis_bottle_curves.csv")
    bot["lab"] = bot.lab.astype(str)
    keyed = {k: d for k, d in bot.groupby(["lab", "test", "material"])}
    rows = []
    # ---- 1. matched timing
    fb_cache = {lab: fbar_from(conds[conds.lab != lab], curves) for lab in conds.lab.unique()}
    trg["ratio_at_trigger"] = [ratio(fb_cache[r.lab], r.cls, r.y_trig, r.t_trig) for _, r in trg.iterrows()]
    for th, d in trg.groupby("thr"):
        for col, name in (("y_trig", "unadjusted yield at trigger"),
                          ("ratio_at_trigger", "time-indexed completion ratio at trigger"),
                          ("est_class", "rate-indexed completion factor at trigger")):
            rows.append(dict(analysis="matched timing", thr=th, method=name, **male(d, col)))
        # fixed day per class = class median trigger day (same median lead time)
        dd = []
        for cls, dc in d.groupby("cls"):
            day = float(np.round(dc.t_avail.median() * 2) / 2)
            for _, r in dc.iterrows():
                tt, yy = CS.case_curve(keyed[(r.lab, r.test, r.material)], day)
                if len(tt) < 2 or not (yy[-1] > 0):
                    continue
                est = ratio(fb_cache[r.lab], cls, yy[-1], tt[-1])
                dd.append(dict(lab=r.lab, cls=cls, ystar=r.ystar, est=est, day=day))
        dd = pd.DataFrame(dd)
        rows.append(dict(analysis="matched timing", thr=th,
                         method="class completion ratio on the class median trigger day", **male(dd, "est")))
    pd.DataFrame(rows).to_csv(OUT / "matched_timing.csv", index=False)

    # ---- 2. contributions of day, class and relative rate (fixed-day estimates)
    m = pd.read_csv(OUT / "iis_fixedday_with_r3.csv")
    m = m[(m.status == "validated") & np.isfinite(m.r3) & (m.r3 > 0) & np.isfinite(m.locked) & np.isfinite(m.P1)]
    m["ae3"] = np.abs(np.log(m.locked / m.ystar))
    m["ae1"] = np.abs(np.log(m.P1 / m.ystar))
    m["lr"] = np.log(m.r3)
    m["lab"] = m.lab.astype(str)
    fits = []
    for y in ("ae1", "ae3"):
        for form in (f"{y} ~ C(day) + C(cls)", f"{y} ~ C(day) + C(cls) + lr", f"{y} ~ lr + C(cls)", f"{y} ~ lr"):
            f = smf.ols(form, data=m).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(m.lab)[0]})
            coef = {k: (round(v, 4), round(f.pvalues[k], 4)) for k, v in f.params.items() if "cls" in k or k == "lr"}
            fits.append(dict(response=y, model=form, r2=f.rsquared, aic=f.aic, coef=str(coef)))
    pd.DataFrame(fits).to_csv(OUT / "error_decomposition.csv", index=False)

    # ---- 3. earlier tests of the same laboratory (2016 round -> 2018 round)
    tests = pd.read_csv(CS.RAW / "IIS-BMP_Hafner2022" / "tests.csv")
    rnd = tests.drop_duplicates("test.id").set_index("test.id").study
    conds = conds.assign(study=conds.test.map(rnd))
    d10 = df[(df.day == 10) & (df.status == "validated")].assign(study=lambda x: x.test.map(rnd))
    tr_all = trg[trg.thr == 0.03].assign(study=lambda x: x.test.map(rnd))
    tr_all["f"] = tr_all.y_trig / tr_all.ystar
    chron = []
    for lab in conds.lab.unique():
        early = conds[(conds.lab == lab) & (conds.study == 1)]
        late10 = d10[(d10.lab == lab) & (d10.study == 2)]
        if early.empty or late10.empty:
            continue
        fb_own = fbar_from(early, curves)
        for _, r in late10.iterrows():
            chron.append(dict(kind="ratio_day10", lab=lab, cls=r.cls, ystar=r.ystar,
                              own=ratio(fb_own, r.cls, r.y_t, r.t_last),
                              other=ratio(fb_cache[lab], r.cls, r.y_t, r.t_last)))
        phi_own = tr_all[(tr_all.lab == lab) & (tr_all.study == 1)].groupby("cls").f.apply(K.gmean)
        for _, r in tr_all[(tr_all.lab == lab) & (tr_all.study == 2)].iterrows():
            chron.append(dict(kind="rate_0.03", lab=lab, cls=r.cls, ystar=r.ystar,
                              own=r.y_trig / phi_own.get(r.cls, np.nan), other=r.est_class))
    Ch = pd.DataFrame(chron)
    Ch.to_csv(OUT / "earlier_tests_same_lab.csv", index=False)
    crow = []
    for kind, d in Ch.groupby("kind"):
        b = d[np.isfinite(d.own) & np.isfinite(d.other)]
        crow.append(dict(kind=kind, own=male(b, "own"), other=male(b, "other")))
    pd.DataFrame(crow).to_csv(OUT / "earlier_tests_same_lab_summary.csv", index=False)

    # ---- 4. lag phase and 5. first-order check
    lagrows, fo = [], []
    for _, r in trg[trg.thr.isin([0.02, 0.03])].iterrows():
        tt, yy = curves[(r.lab_key, r.test, r.material)]
        dt = np.diff(tt)
        rr = np.diff(yy) / np.where(dt > 0, dt, np.nan)
        tau = tt[int(np.nanargmax(rr))]
        k = K.fo_k(tt, yy, r.tstar)
        lagrows.append(dict(thr=r.thr, lab=r.lab, cls=r.cls, tau=tau, ystar=r.ystar, est=r.est_class))
        if np.isfinite(k):
            w = 3.0
            f_at = 1 / (1 + r.r_trig * w / np.expm1(k * w))
            f_ref = 1 / (1 + 0.01 * w / np.expm1(k * w))
            fo.append(dict(thr=r.thr, cls=r.cls, k=k, phi_pred=f_at / f_ref, phi_obs=r.y_trig / r.ystar))
    L = pd.DataFrame(lagrows)
    L["lag"] = pd.cut(L.tau, [-0.1, 1.0, 3.0, np.inf], labels=["<=1 d", "1-3 d", ">3 d"])
    lag_s = []
    for (th, g), d in L.groupby(["thr", "lag"], observed=True):
        lag_s.append(dict(thr=th, lag=g, **male(d, "est")))
    pd.DataFrame(lag_s).to_csv(OUT / "rate_trigger_by_lag.csv", index=False)
    F = pd.DataFrame(fo)
    F.to_csv(OUT / "first_order_window_check.csv", index=False)
    fs = F.groupby(["thr", "cls"]).agg(n=("k", "size"), k_med=("k", "median"),
                                       phi_pred_med=("phi_pred", "median"), phi_obs_med=("phi_obs", "median"))
    fs.to_csv(OUT / "first_order_window_summary.csv")

    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(fits)[["response", "model", "r2", "aic", "coef"]].to_string())
    print(pd.DataFrame(crow).to_string())
    print(pd.DataFrame(lag_s).round(3).to_string())
    print(fs.round(3).to_string())


if __name__ == "__main__":
    main()
