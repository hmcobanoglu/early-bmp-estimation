"""Rate-triggered estimates in the 2023-2024 study and the amount of calibration
data needed by the completion-based estimators.

1. 2023-2024: completion factors from all accepted 2016-2018 conditions applied to the
   rate-triggered yields (no refitting).
2. Number of training laboratories: day-10 class-completion ratio and the 3% rate-
   triggered estimate with completion information from random subsets of 1-20
   training laboratories (outer leave-one-laboratory-out, 200 subsets each).
3. Laboratory's own history: completion curve built only from the other accepted tests
   of the same laboratory (leave-one-test-out), compared with other laboratories.

Run after r01: python -I revision/code/r02_transfer_and_data_needs.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp_early import cases as C               # noqa: E402
from bmp_early import pipeline as P            # noqa: E402
from r01_kinetic_progress import triggers, gmean, lab_male, boot  # noqa: E402

OUT = ROOT / "revision" / "outputs"
NSUB = (1, 2, 3, 5, 10, 20)
REPS = 200


def fbar_from(conds, curves):
    out = {}
    for cls, d in conds.groupby("cls"):
        vals = []
        for _, r in d.iterrows():
            tt, yy = curves[(r.lab_key, r.test, r.material)]
            v = np.interp(P.GRID, tt, yy) / r.ystar
            v[P.GRID > tt.max()] = np.nan
            vals.append(v)
        with np.errstate(all="ignore"):
            mm = np.nanmean(np.vstack(vals), axis=0)
        ok = np.isfinite(mm)
        out[cls] = (P.GRID[ok], mm[ok])
    return out


def ratio(fb, cls, y, tl):
    g = fb.get(cls)
    if g is None or not (y > 0):
        return np.nan
    fr = float(np.interp(tl, g[0], g[1]))
    return y / fr if fr > 0.05 else np.nan


def summarise(d, col):
    per = lab_male(d, col)
    lo, hi = boot(per)
    e = np.log(d[col] / d.ystar)
    ok = np.isfinite(e)
    return dict(n=int(ok.sum()), labs=per.size, male=per.mean(), lo=lo, hi=hi,
                signed=e[ok].groupby(d.lab[ok]).mean().mean(),
                within10=float((np.abs(e[ok]) <= np.log(1.1)).mean()))


def il_part():
    il = pd.read_csv(ROOT / "03_outputs_v2" / "il" / "il_predictions.csv")
    ref = il[il.day == 10].drop_duplicates(["lab", "test", "material"])
    ref = ref[ref.status.isin(["validated", "outside_qc"]) & (ref.cls != "readily")]
    bottles = C.il_bottle_curves()
    keys = list(ref[["lab", "test", "material"]].itertuples(index=False, name=None))
    trg = triggers(bottles, keys).merge(
        ref[["lab", "test", "material", "cls", "round", "ystar", "tstar", "status", "eval_lab", "P1", "locked", "sync"]],
        on=["lab", "test", "material"])
    phi = pd.read_csv(OUT / "completion_factors_rate_trigger.csv", index_col=0)
    trg["est_class"] = [y / phi.loc[th, c] for y, th, c in zip(trg.y_trig, trg.thr, trg.cls)]
    trg["est_pooled"] = [y / phi.loc[th, "pooled"] for y, th in zip(trg.y_trig, trg.thr)]
    trg["saved"] = trg.tstar - trg.t_avail
    trg.to_csv(OUT / "il_rate_trigger.csv", index=False)
    sets = {
        "primary": (trg.status == "validated") & (trg["round"] == 1) & trg.eval_lab & trg.sync,
        "accepted_all": trg.status == "validated",
        "failing": trg.status == "outside_qc",
    }
    rows = []
    for name, mask in sets.items():
        for th, d in trg[mask].groupby("thr"):
            for col in ("y_trig", "est_pooled", "est_class"):
                rows.append(dict(set=name, thr=th, est=col, saved_med=d.saved.median(),
                                 t_med=d.t_avail.median(), **summarise(d, col)))
            for cls, dc in d.groupby("cls"):
                rows.append(dict(set=name, thr=th, est="est_class", cls=cls, saved_med=dc.saved.median(),
                                 t_med=dc.t_avail.median(), tstar_med=dc.tstar.median(),
                                 **summarise(dc, "est_class")))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "il_rate_trigger_summary.csv", index=False)
    # the same conditions at day 10 with the locked methods (for comparison)
    p = il[(il.day == 10)].merge(trg[["lab", "test", "material"]].drop_duplicates(), on=["lab", "test", "material"])
    comp = []
    for name, mask in {"primary": (p.status == "validated") & (p["round"] == 1) & p.eval_lab & p.sync,
                       "accepted_all": p.status == "validated", "failing": p.status == "outside_qc"}.items():
        for col in ("P1", "locked"):
            comp.append(dict(set=name, est=col, **summarise(p[mask], col)))
    pd.DataFrame(comp).to_csv(OUT / "il_day10_same_conditions.csv", index=False)
    return S


def data_needs():
    df, curves = pickle.load(open(ROOT / "03_outputs_v2" / "iis" / "iis_cases.pkl", "rb"))
    df["lab_key"] = df.lab
    df["lab"] = df.lab.astype(str)
    d10 = df[(df.day == 10) & (df.status == "validated")].copy()
    conds = d10.drop_duplicates(["lab", "test", "material"])
    trg = pd.read_csv(OUT / "iis_rate_trigger_lolo.csv")
    trg["lab"] = trg.lab.astype(str)
    trg = trg[(trg.status == "validated") & (trg.thr == 0.03)]
    rng = np.random.default_rng(7)
    labs = sorted(conds.lab.unique())
    rows = []
    for lab in labs:
        others = [g for g in labs if g != lab]
        te = d10[d10.lab == lab]
        tt3 = trg[trg.lab == lab]
        for n in NSUB + (len(others),):
            reps = 1 if n == len(others) else REPS
            for rep in range(reps):
                pick = others if n == len(others) else list(rng.choice(others, n, replace=False))
                tr = conds[conds.lab.isin(pick)]
                fb = fbar_from(tr, curves)
                for _, r in te.iterrows():
                    est = ratio(fb, r.cls, r.y_t, r.t_last)
                    rows.append(dict(kind="ratio_day10", heldout=lab, n_train=n, rep=rep, cls=r.cls,
                                     err=np.log(est / r.ystar) if np.isfinite(est) else np.nan))
                trt = trg[trg.lab.isin(pick)]
                phic = trt.groupby("cls").f.apply(gmean)
                for _, r in tt3.iterrows():
                    ph = phic.get(r.cls, np.nan)
                    rows.append(dict(kind="rate3", heldout=lab, n_train=n, rep=rep, cls=r.cls,
                                     err=np.log(r.y_trig / ph / r.ystar) if np.isfinite(ph) else np.nan))
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "training_size_errors.csv", index=False)
    # summary: per rep lab-weighted MALE over held-out labs, then median and 10-90% over reps
    agg = (L.dropna(subset=["err"]).assign(a=lambda x: x.err.abs())
           .groupby(["kind", "n_train", "rep", "heldout"]).a.mean().groupby(["kind", "n_train", "rep"]).mean()
           .groupby(["kind", "n_train"]).agg(male_med="median", q10=lambda x: x.quantile(0.1),
                                              q90=lambda x: x.quantile(0.9)))
    cover = (L.groupby(["kind", "n_train"]).err.apply(lambda x: float(np.isfinite(x).mean())).rename("coverage"))
    agg = agg.join(cover)
    agg.to_csv(OUT / "training_size_summary.csv")
    print(agg.round(3).to_string())

    # own-laboratory history (leave-one-test-out within the laboratory)
    own = []
    for lab, dl in conds.groupby("lab"):
        for test in dl.test.unique():
            tr = dl[dl.test != test]
            if tr.empty:
                continue
            fb = fbar_from(tr, curves)
            fb_x = fbar_from(conds[conds.lab != lab], curves)
            for _, r in d10[(d10.lab == lab) & (d10.test == test)].iterrows():
                e_own = ratio(fb, r.cls, r.y_t, r.t_last)
                e_x = ratio(fb_x, r.cls, r.y_t, r.t_last)
                own.append(dict(lab=lab, test=test, cls=r.cls, ystar=r.ystar, own=e_own, other=e_x))
    O = pd.DataFrame(own)
    O.to_csv(OUT / "own_laboratory_history.csv", index=False)
    both = O[np.isfinite(O.own) & np.isfinite(O.other)]
    s_own, s_x = summarise(both, "own"), summarise(both, "other")
    diff = (np.abs(np.log(both.own / both.ystar)) - np.abs(np.log(both.other / both.ystar))).groupby(both.lab).mean()
    lo, hi = boot(diff)
    res = dict(n_cond=len(both), labs=both.lab.nunique(), own=s_own, other=s_x,
               diff=float(diff.mean()), diff_lo=lo, diff_hi=hi, own_better=int((diff < 0).sum()))
    print(res)
    pd.Series({k: str(v) for k, v in res.items()}).to_csv(OUT / "own_laboratory_summary.csv")


if __name__ == "__main__":
    S = il_part()
    print(S[S.cls.isna()][["set", "thr", "est", "n", "labs", "male", "lo", "hi", "signed", "within10", "saved_med"]].round(3).to_string())
    print(S[S.cls.notna() & (S.set == "accepted_all")][["thr", "cls", "n", "male", "within10", "t_med", "saved_med", "tstar_med"]].round(3).to_string())
    print(pd.read_csv(OUT / "il_day10_same_conditions.csv").round(3).to_string())
    data_needs()
