"""Threshold-time rule of Da Silva et al. (2018) applied to the same conditions.

At each new observation the first-order model S = B0[1 - exp(-k t)] is fitted to all
net SMP data up to that time; the estimate is reported at the first observation time
t >= 1.892 k^-0.908 (k from the current fit, d^-1). No calibration data are used. A second variant fits the
model to the data after the lag end (Hafner et al., 2022 definition), with time counted
from the lag end.

Run after r01: python -I revision/code/r03_published_rule.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp_early import cases as C               # noqa: E402
from r01_kinetic_progress import lab_male, boot, TGRID  # noqa: E402

OUT = ROOT / "revision" / "outputs"


def fit_fo(tt, yy):
    if len(tt) < 4 or not (yy[-1] > 0):
        return np.nan, np.nan
    try:
        s = least_squares(lambda p: p[0] * (1 - np.exp(-p[1] * tt)) - yy,
                          x0=[yy[-1] * 1.2, 0.2], bounds=([0, 1e-3], [20 * yy[-1], 5]))
    except Exception:
        return np.nan, np.nan
    return (s.x[0], s.x[1]) if s.success else (np.nan, np.nan)


def lagged(tt, yy):
    """Data after the lag end (interval before the highest production rate), time reset."""
    dt = np.diff(tt)
    r = np.diff(yy) / np.where(dt > 0, dt, np.nan)
    j = int(np.nanargmax(r))
    sel = tt >= tt[j]
    return tt[sel] - tt[j], yy[sel] - yy[j], yy[j]


def run(bottles, ref, lag=False):
    keyed = {k: d for k, d in bottles.groupby(["lab", "test", "material"])}
    rows = []
    for _, r in ref.iterrows():
        b = keyed.get((r.lab, r.test, r.material))
        if b is None:
            continue
        last = None
        for t in TGRID:
            tt, yy = C.case_curve(b, t)
            if len(tt) < 4 or tt[-1] == last:
                continue
            last = tt[-1]
            if lag:
                x, y, y0 = lagged(tt, yy)
                b0, k = fit_fo(x, y)
                b0 = b0 + y0
                tel = x[-1] if len(x) else 0
            else:
                b0, k = fit_fo(tt, yy)
                tel = tt[-1]
            if not np.isfinite(k):
                continue
            if tel >= 1.892 * k ** -0.908:
                rows.append(dict(lab=r.lab, test=r.test, material=r.material, cls=r.cls,
                                 status=r.status, ystar=r.ystar, tstar=r.tstar,
                                 t_trig=tt[-1], t_avail=t, est=b0, k=k))
                break
    return pd.DataFrame(rows)


def summary(T, label):
    out = []
    for status, d in T.groupby("status"):
        for cls, dc in [("all", d)] + list(d.groupby("cls")):
            per = lab_male(dc, "est")
            lo, hi = boot(per)
            e = np.log(dc.est / dc.ystar)
            out.append(dict(data=label, status=status, cls=cls, n=len(dc), labs=per.size,
                            male=per.mean(), lo=lo, hi=hi, signed=e.groupby(dc.lab).mean().mean(),
                            within10=float((np.abs(e) <= np.log(1.1)).mean()),
                            t_med=dc.t_avail.median(), saved_med=(dc.tstar - dc.t_avail).median()))
    return out


def main():
    m = pd.read_csv(OUT / "iis_fixedday_with_r3.csv")
    m["lab"] = m.lab.astype(str)
    ref = m.drop_duplicates(["lab", "test", "material"])
    ref = ref[ref.status.isin(["validated", "outside_qc"])]
    bot = pd.read_csv(C.PROC / "iis_bottle_curves.csv")
    bot["lab"] = bot.lab.astype(str)
    for lag in (False, True):
        tag = "_lag" if lag else ""
        T1 = run(bot, ref, lag)
        il = pd.read_csv(ROOT / "03_outputs_v2" / "il" / "il_predictions.csv")
        ri = il[il.day == 10].drop_duplicates(["lab", "test", "material"])
        ri = ri[ri.status.isin(["validated", "outside_qc"]) & (ri.cls != "readily")]
        T2 = run(C.il_bottle_curves(), ri, lag)
        T2 = T2.merge(ri[["lab", "test", "material", "round", "eval_lab", "sync"]], on=["lab", "test", "material"])
        T1.to_csv(OUT / f"iis_dasilva{tag}.csv", index=False)
        T2.to_csv(OUT / f"il_dasilva{tag}.csv", index=False)
        S = pd.DataFrame(summary(T1, "iis") + summary(T2, "il_all") +
                         summary(T2[(T2["round"] == 1) & T2.eval_lab & T2.sync], "il_primary"))
        S.to_csv(OUT / f"dasilva_summary{tag}.csv", index=False)
        print(tag)
        print(S.round(3).to_string())


if __name__ == "__main__":
    main()
