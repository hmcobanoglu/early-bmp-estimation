"""Additional details of the transfer to the 2023-2024 study.

1. Day-10 cellulose ratio (net cellulose yield of the same test on day 10 divided by the
   mean day-10 yield of accepted 2016-2018 cellulose conditions) as a screen in the
   2023-2024 study: test-level agreement with the cellulose criteria and day-10 errors of
   non-cellulose conditions with synchronous blank measurements.
2. Signed day-10 error in the primary set, leave-one-laboratory-out range, and the
   fraction of the reference reached on day 10 compared with the 2016-2018 study.
3. Whey (readily degradable class, calibrated on cellulose): day-10 fixed-day errors and
   rate-triggered estimates with the 2016-2018 completion factors.
4. Sample of the ln r3 regression (condition-days used and excluded).

Run after r01 and r02: python -I revision/code/r16_transfer_details.py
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
from bmp_early import cases as C                     # noqa: E402
from r01_kinetic_progress import triggers           # noqa: E402

OUT = ROOT / "revision" / "outputs"
V2 = ROOT / "03_outputs_v2"
res = {}


def labmean(e, lab):
    return float(e.groupby(lab).mean().mean())


il = pd.read_csv(V2 / "il" / "il_predictions.csv", dtype={"lab": str})
iis = pd.read_csv(V2 / "iis" / "iis_lolo_predictions.csv", dtype={"lab": str})
locked = pickle.load(open(V2 / "iis" / "iis_models_locked.pkl", "rb"))
cel10 = float(locked[10]["cel_mean_yt"])
res["cel_mean_day10_2016_2018"] = round(cel10, 1)
cel_folds = [iis[(iis.day == 10) & (iis.base == "CEL") & (iis.status == "validated") & (iis.lab != lab)].y_t.mean()
             for lab in iis.lab.unique()]
res["cel_mean_day10_folds_range"] = [round(min(cel_folds), 1), round(max(cel_folds), 1)]

# ---- 1. cellulose screen in 2023-2024
d10 = il[il.day == 10]
ri = pd.read_csv(V2 / "il" / "il_references.csv", dtype={"lab": str})
test_ok = ri.groupby("test").status.apply(lambda s: (s == "validated").any())
tst = d10[d10.base != "Cellulose"].groupby("test").agg(y_cel=("y_cel_t", "first"), lab=("lab", "first")).dropna()
tst["low"] = tst.y_cel / cel10 < 0.9
tst["passed"] = tst.index.map(test_ok)
tp = int((tst.low & ~tst.passed).sum())
fp = int((tst.low & tst.passed).sum())
fn = int((~tst.low & ~tst.passed).sum())
tn = int((~tst.low & tst.passed).sum())
res["il_screen_tests"] = dict(tests=len(tst), low=tp + fp, low_failing=tp, failing=tp + fn, passed=fp + tn,
                              passed_not_low=tn, ppv=round(tp / (tp + fp), 3), sensitivity=round(tp / (tp + fn), 3),
                              specificity=round(tn / (tn + fp), 3))
obs = d10[d10.status.isin(["validated", "outside_qc"]) & (d10.base != "Cellulose") & d10.sync].copy()
obs["grp"] = np.where(obs.y_cel_t / cel10 < 0.9, "low", "not_low")
obs = obs[np.isfinite(obs.y_cel_t)]
grp = {}
for col in ("locked", "P1"):
    x = obs[np.isfinite(obs[col]) & (obs[col] > 0)].copy()
    x["e"] = np.log(x[col] / x.ystar)
    grp[col] = {g: dict(n=len(v), labs=int(v.lab.nunique()), male=round(labmean(v.e.abs(), v.lab), 3),
                        signed=round(labmean(v.e, v.lab), 3), share_failing=round(float((v.status == "outside_qc").mean()), 2))
                for g, v in x.groupby("grp")}
res["il_screen_errors_day10"] = grp

# ---- 2. signed error in the primary set
prim = d10[(d10.status == "validated") & (d10["round"] == 1) & d10.eval_lab & d10.sync & (d10.base != "Cellulose")].copy()
sig = {}
for col in ("locked", "P1", "C1"):
    e = np.log(prim[col] / prim.ystar)
    per = e.groupby(prim.lab).mean()
    loo = [per.drop(lab).mean() for lab in per.index]
    sig[col] = dict(signed=round(per.mean(), 3), loo=[round(min(loo), 3), round(max(loo), 3)],
                    negative=int((e < 0).sum()), n=len(e))
res["il_primary_signed_day10"] = sig
prim["f"] = prim.y_t / prim.ystar
res["il_primary_fraction_day10"] = prim.groupby("base").f.median().round(3).to_dict()
res["il_primary_tstar"] = prim.groupby("base").tstar.median().to_dict()
q = iis[(iis.day == 10) & (iis.status == "validated")].copy()
q["f"] = q.y_t / q.ystar
res["iis_fraction_day10"] = q.groupby("cls").f.median().round(3).to_dict()
trg = pd.read_csv(OUT / "il_rate_trigger.csv", dtype={"lab": str})
tp_ = trg[(trg.status == "validated") & (trg["round"] == 1) & trg.eval_lab & trg.sync]
res["il_primary_rate_signed"] = {str(th): round(labmean(np.log(v.est_class / v.ystar), v.lab), 3) for th, v in tp_.groupby("thr")}

# ---- 3. whey
w = d10[(d10.base == "Whey") & (d10.status == "validated")]
wf = {}
for name, m in (("synchronous_nonreference", w.eval_lab & w.sync), ("all_accepted", w.status == "validated")):
    v = w[m]
    wf[name] = {col: dict(n=len(v), labs=int(v.lab.nunique()),
                          male=round(labmean(np.log(v[col] / v.ystar).abs(), v.lab), 3),
                          signed=round(labmean(np.log(v[col] / v.ystar), v.lab), 3)) for col in ("locked", "P1")}
res["whey_day10"] = wf
phi = pd.read_csv(OUT / "completion_factors_rate_trigger.csv", index_col=0)
keys = list(w[["lab", "test", "material"]].itertuples(index=False, name=None))
wt = triggers(C.il_bottle_curves(), keys).merge(w[["lab", "test", "material", "ystar", "tstar", "eval_lab", "sync"]],
                                               on=["lab", "test", "material"])
wt["est"] = [y / phi.loc[th, "readily"] for y, th in zip(wt.y_trig, wt.thr)]
wt["saved"] = wt.tstar - wt.t_avail
wr = {}
for th, v in wt.groupby("thr"):
    e = np.log(v.est / v.ystar)
    wr[str(th)] = dict(n=len(v), of=len(w), labs=int(v.lab.nunique()), male=round(labmean(e.abs(), v.lab), 3),
                       signed=round(labmean(e, v.lab), 3), within10=int((e.abs() <= np.log(1.1)).sum()),
                       lead_med=float(v.saved.median()))
res["whey_rate_trigger"] = wr
wt.to_csv(OUT / "il_whey_rate_trigger.csv", index=False)

# ---- 4. sample of the ln r3 regression
m = pd.read_csv(OUT / "iis_fixedday_with_r3.csv")
m = m[(m.status == "validated") & np.isfinite(m.locked) & np.isfinite(m.P1)]
res["lnr3_regression"] = dict(condition_days=int((np.isfinite(m.r3) & (m.r3 > 0)).sum()),
                              labs=int(m[np.isfinite(m.r3) & (m.r3 > 0)].lab.nunique()),
                              r3_nonpositive=int((m.r3 <= 0).sum()), r3_undefined=int(m.r3.isna().sum()))

# ---- reference laboratories in the first round
ref1 = d10[(d10.status == "validated") & (d10["round"] == 1) & ~d10.eval_lab]
res["reference_labs_round1"] = dict(conditions=len(ref1), tests=int(ref1.test.nunique()),
                                    tests_synchronous=int(ref1[ref1.sync].test.nunique()),
                                    noncellulose_synchronous=int(((ref1.base != "Cellulose") & ref1.sync).sum()))

json.dump(res, open(OUT / "transfer_details.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
