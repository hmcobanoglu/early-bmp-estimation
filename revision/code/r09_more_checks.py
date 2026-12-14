"""Further checks of the rate-triggered estimate.

1. Completion factor: arithmetic mean, geometric mean, median and laboratory-weighted
   geometric mean of Y/B_ref at the trigger (2016-2018, LOLO).
2. Reference at 0.5% net 3 d: factors calibrated against the 1% reference used
   unchanged; between-rule deviation |ln(B0.5/B1)| on the same conditions.
3. Tests failing the cellulose criteria: errors by reason of failure; conditions
   without a trigger.
4. 2023-2024 primary set: range when one laboratory at a time is left out.
5. Renewed acceleration after the trigger (relative rate rising above the threshold
   again later in the full curve).

Run after r01-r02: python -I revision/code/r09_more_checks.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r01_kinetic_progress as K               # noqa: E402

OUT = ROOT / "revision" / "outputs"


def labmale(e, labs):
    return float(np.abs(e).groupby(labs).mean().mean())


def main():
    res = {}
    T = pd.read_csv(OUT / "iis_rate_trigger_lolo.csv", dtype={"lab": str})
    acc = T[T.status == "validated"].copy()
    acc["f"] = acc.y_trig / acc.ystar
    # 1. factor estimators
    rows = []
    for th, d in acc[acc.thr.isin([0.02, 0.03])].groupby("thr"):
        ests = {k: [] for k in ("arith", "geom", "median", "geom_labw")}
        for lab in d.lab.unique():
            tr, te = d[d.lab != lab], d[d.lab == lab]
            for k in ests:
                if k == "arith":
                    ph = tr.groupby("cls").f.mean()
                elif k == "geom":
                    ph = tr.groupby("cls").f.apply(K.gmean)
                elif k == "median":
                    ph = tr.groupby("cls").f.median()
                else:
                    ph = tr.groupby(["cls", "lab"]).f.apply(lambda x: np.log(x).mean()).groupby("cls").mean().apply(np.exp)
                ests[k].append(np.log(te.y_trig / te.cls.map(ph) / te.ystar).rename(k))
        for k, v in ests.items():
            e = pd.concat(v)
            rows.append(dict(thr=th, estimator=k, male=labmale(e, d.loc[e.index, "lab"])))
    res["factor_estimators"] = rows
    # 2. 0.5% reference with 1%-calibrated factors
    o = pd.read_csv(OUT / "iis_ystar_0p5_bottles.csv")
    g = (o.groupby(["test.id", "cond"]).agg(y05=("cvCH4", "mean"), rr05=("rrvCH4", "max"))
         .reset_index().rename(columns={"test.id": "test", "cond": "material"}))
    b5 = acc.merge(g, on=["test", "material"])
    b5 = b5[b5.rr05 < 0.5]
    r2 = []
    for th, d in b5[b5.thr.isin([0.02, 0.03])].groupby("thr"):
        r2.append(dict(thr=th, n=len(d), labs=d.lab.nunique(),
                       male_vs_0p5_unchanged=labmale(np.log(d.est_class / d.y05), d.lab),
                       male_vs_1p_same=labmale(np.log(d.est_class / d.ystar), d.lab),
                       rule_dev=labmale(np.log(d.y05 / d.ystar), d.lab)))
    res["reference_0p5"] = r2
    # 3. failing tests by reason
    ref = pd.read_csv(ROOT / "03_outputs_v2" / "iis" / "iis_references.csv", dtype={"lab": str})
    cel = ref[ref.material.str.startswith("CEL|")].assign(pref=lambda x: (x.material != "CEL|2").astype(int)) \
        .sort_values(["test", "pref"]).drop_duplicates("test").set_index("test")

    def reason(t):
        if t not in cel.index:
            return "no cellulose control"
        c = cel.loc[t]
        rs = []
        if not c.complete:
            rs.append("incomplete")
        if not (340 <= c.ystar <= 395):
            rs.append("BMP outside range")
        if not (c.rsd <= 6):
            rs.append("RSD > 6%")
        return " + ".join(rs) if rs else "none"
    fail = T[T.status == "outside_qc"].copy()
    fail["reason"] = fail.test.map(reason)
    r3 = []
    for (th, rs), d in fail[fail.thr.isin([0.02, 0.03])].groupby(["thr", "reason"]):
        r3.append(dict(thr=th, reason=rs, n=len(d), labs=d.lab.nunique(),
                       male=labmale(np.log(d.est_class / d.ystar), d.lab)))
    n_fail = int((ref.status == "outside_qc").sum())
    res["failing_by_reason"] = r3
    res["failing_no_trigger"] = {str(th): n_fail - int((fail.thr == th).sum()) for th in (0.02, 0.03)}
    # 4. IL primary leave-one-lab-out
    il = pd.read_csv(OUT / "il_rate_trigger.csv", dtype={"lab": str})
    p = il[(il.status == "validated") & (il["round"] == 1) & il.eval_lab & il.sync]
    r4 = []
    for th, d in p[p.thr.isin([0.02, 0.03])].groupby("thr"):
        vals = [labmale(np.log(d[d.lab != g].est_class / d[d.lab != g].ystar), d[d.lab != g].lab) for g in d.lab.unique()]
        r4.append(dict(thr=th, full=labmale(np.log(d.est_class / d.ystar), d.lab), lo=min(vals), hi=max(vals)))
    res["il_primary_leave_one_lab"] = r4
    # 5. renewed acceleration after the trigger (full curves)
    df, curves = pickle.load(open(ROOT / "03_outputs_v2" / "iis" / "iis_cases.pkl", "rb"))
    ck = {(str(k[0]), k[1], k[2]): v for k, v in curves.items()}
    r5 = []
    for th, d in acc[acc.thr.isin([0.02, 0.03])].groupby("thr"):
        flag = []
        for _, r in d.iterrows():
            tt, yy = ck[(r.lab, r.test, r.material)]
            later = tt[(tt > r.t_trig + 1) & (tt <= r.tstar)]
            rr = [K.r3(tt[tt <= x], yy[tt <= x]) for x in later]
            flag.append(bool(np.nanmax(rr) > 1.5 * th) if len(rr) else False)
        d = d.assign(flag=flag)
        r5.append(dict(thr=th, n=len(d), renewed=int(d.flag.sum()),
                       male_renewed=labmale(np.log(d[d.flag].est_class / d[d.flag].ystar), d[d.flag].lab) if d.flag.any() else np.nan,
                       male_other=labmale(np.log(d[~d.flag].est_class / d[~d.flag].ystar), d[~d.flag].lab)))
    res["renewed_acceleration"] = r5
    import json
    json.dump(res, open(OUT / "more_checks.json", "w"), indent=1, default=float)
    for k, v in res.items():
        print(k)
        print(pd.DataFrame(v).round(3).to_string() if isinstance(v, list) else v)


if __name__ == "__main__":
    main()
