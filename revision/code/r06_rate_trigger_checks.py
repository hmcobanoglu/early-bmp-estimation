"""Checks of the rate-triggered estimate (2016-2018, accepted conditions, LOLO):
window length of the relative rate (2, 3, 5 d), reference at the 0.5% net 3 d
criterion in place of 1% net 3 d, spread of the completion factor between
laboratories, and dependence on the measurement interval.

Run after r00, r01: python -I revision/code/r06_rate_trigger_checks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp_early import cases as C                       # noqa: E402
import r01_kinetic_progress as K                       # noqa: E402

OUT = ROOT / "revision" / "outputs"
THS = (0.02, 0.03)


def lolo_est(trg, ycol="ystar"):
    out = []
    for th, d in trg.groupby("thr"):
        for lab in d.lab.unique():
            tr = d[d.lab != lab]
            phic = (tr.y_trig / tr[ycol]).groupby(tr.cls).apply(K.gmean)
            te = d[d.lab == lab].copy()
            te["est"] = te.y_trig / te.cls.map(phic)
            out.append(te)
    return pd.concat(out)


def summ(T, ycol, label):
    rows = []
    for th, d in T.groupby("thr"):
        e = np.log(d.est / d[ycol])
        per = e.abs().groupby(d.lab).mean()
        lo, hi = K.boot(per)
        rows.append(dict(check=label, thr=th, n=len(d), male=per.mean(), lo=lo, hi=hi,
                         within10=float((e.abs() <= np.log(1.1)).mean()),
                         saved_med=(d.tstar - d.t_avail).median()))
    return rows


def main():
    m = pd.read_csv(OUT / "iis_fixedday_with_r3.csv")
    m["lab"] = m.lab.astype(str)
    ref = m.drop_duplicates(["lab", "test", "material"])
    ref = ref[ref.status == "validated"][["lab", "test", "material", "cls", "ystar", "tstar"]]
    keys = list(ref[["lab", "test", "material"]].itertuples(index=False, name=None))
    bot = pd.read_csv(C.PROC / "iis_bottle_curves.csv")
    bot["lab"] = bot.lab.astype(str)
    rows = []
    base = None
    K.THR = THS
    for win in (2.0, 3.0, 5.0):
        K.WIN = win
        K.r3.__defaults__ = (win,)
        trg = K.triggers(bot, keys).merge(ref, on=["lab", "test", "material"])
        if win == 3.0:
            base = trg.copy()
        rows += summ(lolo_est(trg), "ystar", f"window {win:g} d")
    K.r3.__defaults__ = (3.0,)
    # reference at 0.5% net 3 d
    o = pd.read_csv(OUT / "iis_ystar_0p5_bottles.csv")
    g = (o.groupby(["test.id", "cond"]).agg(y05=("cvCH4", "mean"), rr05=("rrvCH4", "max"))
         .reset_index().rename(columns={"test.id": "test", "cond": "material"}))
    b5 = base.merge(g, on=["test", "material"])
    b5 = b5[b5.rr05 < 0.5]
    rows += summ(lolo_est(b5, "y05"), "y05", "reference 0.5% net 3 d")
    # spread of the completion factor at the trigger
    sp = []
    for (th, cls), d in base.groupby(["thr", "cls"]):
        lf = np.log(d.y_trig / d.ystar)
        lab_mean = lf.groupby(d.lab).mean()
        sp.append(dict(thr=th, cls=cls, n=len(d), labs=lab_mean.size, phi=float(np.exp(lf.mean())),
                       sd_ln=float(lf.std()), sd_between_labs=float(lab_mean.std())))
    pd.DataFrame(sp).to_csv(OUT / "phi_spread.csv", index=False)
    # measurement interval: median spacing of the substrate observations before the trigger
    T = lolo_est(base)
    keyed = {k: d for k, d in bot.groupby(["lab", "test", "material"])}
    sp_med = []
    for _, r in T.iterrows():
        tt = np.sort(keyed[(r.lab, r.test, r.material)].time.unique())
        tt = tt[tt <= r.t_trig]
        sp_med.append(np.median(np.diff(tt)) if len(tt) > 2 else np.nan)
    T["spacing"] = sp_med
    T["band"] = pd.cut(T.spacing, [0, 1.01, 2.01, 3.01, np.inf], labels=["<=1 d", "1-2 d", "2-3 d", ">3 d"])
    T["ae"] = np.abs(np.log(T.est / T.ystar))
    ms = T.groupby(["thr", "band"], observed=True).agg(n=("ae", "size"), mae=("ae", "mean")).reset_index()
    ms.to_csv(OUT / "rate_trigger_by_spacing.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "rate_trigger_checks.csv", index=False)
    print(R.round(3).to_string())
    print(pd.DataFrame(sp).round(3).to_string())
    print(ms.round(3).to_string())


if __name__ == "__main__":
    main()
