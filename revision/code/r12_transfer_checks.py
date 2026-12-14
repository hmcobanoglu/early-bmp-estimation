"""Further checks of timing, transfer and reference definition.

1. Matched timing by class (time-indexed class-completion ratio at the trigger time).
2. Leave-one-material-out within the feed class (2016-2018): completion curves and
   factors from the other two feeds of the training laboratories.
3. Reference at the last measurement of the full curve (rate-triggered estimate).
4. All complete conditions regardless of cellulose status, and conditions whose test had
   a day-10 cellulose ratio of at least 0.9.
5. Fixed-day (day 10) and rate-triggered errors by lag duration.
6. Effect of the cellulose adjustment by class (day 10).
7. Gap between the 0.01 d^-1 trigger and the criterion day (bottle-level t*).

Run after r01-r09: python -I revision/code/r12_transfer_checks.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp_early import pipeline as P            # noqa: E402
import r01_kinetic_progress as K               # noqa: E402
from r02_transfer_and_data_needs import fbar_from, ratio  # noqa: E402

OUT = ROOT / "revision" / "outputs"


def lm(e, labs):
    e = pd.Series(np.asarray(e, float), index=labs.index)
    ok = np.isfinite(e)
    per = e[ok].abs().groupby(labs[ok]).mean()
    lo, hi = K.boot(per)
    return dict(n=int(ok.sum()), labs=int(per.size), male=float(per.mean()), lo=lo, hi=hi)


def main():
    res = {}
    df, curves = pickle.load(open(ROOT / "03_outputs_v2" / "iis" / "iis_cases.pkl", "rb"))
    df["lab_key"] = df.lab
    df["lab"] = df.lab.astype(str)
    conds = df[df.status == "validated"].drop_duplicates(["lab", "test", "material"])
    T = pd.read_csv(OUT / "iis_rate_trigger_lolo.csv", dtype={"lab": str})
    T = T.merge(df.drop_duplicates(["lab", "test", "material"])[["lab", "test", "material", "lab_key", "base"]],
                on=["lab", "test", "material"])
    acc = T[T.status == "validated"].copy()
    # 1. matched timing by class
    fb_cache = {lab: fbar_from(conds[conds.lab != lab], curves) for lab in conds.lab.unique()}
    acc["ratio_at"] = [ratio(fb_cache[r.lab], r.cls, r.y_trig, r.t_trig) for _, r in acc.iterrows()]
    r1 = []
    for (th, cls), d in acc[acc.thr.isin([0.02, 0.03])].groupby(["thr", "cls"]):
        r1.append(dict(thr=th, cls=cls, rate=lm(np.log(d.est_class / d.ystar), d.lab),
                       ratio_at=lm(np.log(d.ratio_at / d.ystar), d.lab),
                       unadj=lm(np.log(d.y_trig / d.ystar), d.lab), t_med=float(d.t_avail.median())))
    res["matched_by_class"] = r1
    # 2. leave-one-material-out within feeds
    feeds = ["SA", "SB", "SC"]
    d10 = df[(df.day == 10) & (df.status == "validated")]
    r2 = []
    for th in (0.02, 0.03):
        rows = []
        a = acc[acc.thr == th]
        for lab in a.lab.unique():
            for mat in feeds:
                te = a[(a.lab == lab) & (a.base == mat)]
                if te.empty:
                    continue
                tr = a[(a.lab != lab) & (a.cls == "feed") & (a.base != mat)]
                phi = K.gmean(tr.y_trig / tr.ystar)
                for _, r in te.iterrows():
                    rows.append(dict(lab=lab, mat=mat, e=np.log(r.y_trig / phi / r.ystar), e_all=np.log(r.est_class / r.ystar)))
        R = pd.DataFrame(rows)
        r2.append(dict(kind=f"rate {th}", lomo=lm(R.e, R.lab), all_feeds=lm(R.e_all, R.lab),
                       by_mat={m: lm(R[R.mat == m].e, R[R.mat == m].lab)["male"] for m in feeds}))
    rows = []
    for lab in d10.lab.unique():
        for mat in feeds:
            te = d10[(d10.lab == lab) & (d10.base == mat)]
            if te.empty:
                continue
            tr = conds[(conds.lab != lab) & (conds.cls == "feed") & (conds.base != mat)]
            fb = fbar_from(tr, curves)
            fb_all = fb_cache[lab]
            for _, r in te.iterrows():
                rows.append(dict(lab=lab, mat=mat, e=np.log(ratio(fb, "feed", r.y_t, r.t_last) / r.ystar),
                                 e_all=np.log(ratio(fb_all, "feed", r.y_t, r.t_last) / r.ystar)))
    R = pd.DataFrame(rows)
    r2.append(dict(kind="ratio day 10", lomo=lm(R.e, R.lab), all_feeds=lm(R.e_all, R.lab),
                   by_mat={m: lm(R[R.mat == m].e, R[R.mat == m].lab)["male"] for m in feeds}))
    res["leave_one_feed_out"] = r2
    # 3. reference at the last measurement
    ck = {(str(k[0]), k[1], k[2]): v for k, v in curves.items()}
    acc["ylast"] = [ck[(r.lab, r.test, r.material)][1][-1] for _, r in acc.iterrows()]
    r3 = []
    for th, d in acc[acc.thr.isin([0.02, 0.03])].groupby("thr"):
        ph = {}
        ests = []
        for lab in d.lab.unique():
            tr, te = d[d.lab != lab], d[d.lab == lab]
            phic = (tr.y_trig / tr.ylast).groupby(tr.cls).apply(K.gmean)
            ests.append(np.log(te.y_trig / te.cls.map(phic) / te.ylast))
        e = pd.concat(ests)
        r3.append(dict(thr=th, refit=lm(e, d.loc[e.index, "lab"]),
                       unchanged=lm(np.log(d.est_class / d.ylast), d.lab),
                       ref_diff=lm(np.log(d.ylast / d.ystar), d.lab)))
    res["reference_last_measurement"] = r3
    # 4. status-independent and cellulose-ratio conditional
    cr = pd.read_csv(ROOT / "03_outputs_v2" / "results" / "cellulose_ratio_day10.csv", dtype={"lab": str})
    crt = cr.drop_duplicates("test").set_index("test").cel_ratio
    r4 = []
    for th in (0.02, 0.03):
        d = T[(T.thr == th)]
        d = d.assign(cr=d.test.map(crt))
        r4.append(dict(thr=th, all_complete=lm(np.log(d.est_class / d.ystar), d.lab),
                       cel_ratio_ge_0p9=lm(np.log(d[d.cr >= 0.9].est_class / d[d.cr >= 0.9].ystar), d[d.cr >= 0.9].lab),
                       cel_ratio_lt_0p9=lm(np.log(d[d.cr < 0.9].est_class / d[d.cr < 0.9].ystar), d[d.cr < 0.9].lab)))
    res["status_independent"] = r4
    # 5. lag: day-10 corrected model and rate-triggered estimate
    pr = pd.read_csv(ROOT / "03_outputs_v2" / "iis" / "iis_lolo_predictions.csv", dtype={"lab": str})
    p10 = pr[(pr.day == 10) & (pr.status == "validated")].copy()

    def tau_of(lab, test, mat):
        tt, yy = ck[(lab, test, mat)]
        dt = np.diff(tt)
        rr = np.diff(yy) / np.where(dt > 0, dt, np.nan)
        return tt[int(np.nanargmax(rr))]
    p10["tau"] = [tau_of(r.lab, r.test, r.material) for _, r in p10.iterrows()]
    p10["lag"] = pd.cut(p10.tau, [-0.1, 1.0, 3.0, np.inf], labels=["<=1 d", "1-3 d", ">3 d"])
    r5 = []
    for g, d in p10.groupby("lag", observed=True):
        r5.append(dict(lag=str(g), day10_corrected=lm(np.log(d.locked / d.ystar), d.lab),
                       day10_ratio=lm(np.log(d.P1 / d.ystar), d.lab)))
    res["fixed_day_by_lag"] = r5
    # 6. cellulose adjustment by class (day 10, accepted and failing)
    r6 = []
    for st in ("validated", "outside_qc"):
        d = pr[(pr.day == 10) & (pr.status == st) & (pr.base != "CEL")]
        for cls, dc in d.groupby("cls"):
            ok = np.isfinite(dc.C1) & np.isfinite(dc.P1)
            dc = dc[ok]
            diff = (np.abs(np.log(dc.C1 / dc.ystar)) - np.abs(np.log(dc.P1 / dc.ystar))).groupby(dc.lab).mean()
            lo, hi = K.boot(diff)
            r6.append(dict(status=st, cls=cls, n=len(dc), diff=float(diff.mean()), lo=lo, hi=hi))
    res["cellulose_adjustment_by_class"] = r6
    # 7. gap between the 0.01 trigger and t*
    g = T[(T.thr == 0.01) & (T.status == "validated")]
    res["gap_0p01_tstar"] = dict(median=float((g.tstar - g.t_avail).median()),
                                 q25=float((g.tstar - g.t_avail).quantile(0.25)),
                                 q75=float((g.tstar - g.t_avail).quantile(0.75)))
    json.dump(res, open(OUT / "transfer_checks.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 3)))


if __name__ == "__main__":
    main()
