"""Sensitivity of the first-order based estimates to two settings (day 10, 2016-2018,
leave-one-laboratory-out): the multiplier of the upper bound on the asymptote
(1.1 in the main analysis) and the regression used for the residual correction
(ridge in the main analysis; ordinary least squares as the alternative).

Run: python -I revision/code/r04_model_settings.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp_early import estimators as E        # noqa: E402
from bmp_early import pipeline as P          # noqa: E402
from r01_kinetic_progress import boot        # noqa: E402

OUT = ROOT / "revision" / "outputs"


def fit(train, curves, day, mult=1.1, reg="ridge"):
    tr = train[(train.status == "validated") & (train.day == day)].copy()
    model = {"day": day, "fbar": P._fbar(tr, curves)}
    tr = tr[tr.y_t > 0]
    model["kappa"] = {c: mult * float(np.nanmax(d.ystar / d.y_t)) for c, d in tr.groupby("cls")}
    cel = tr.loc[tr.base.isin(["CEL", "Cellulose"]), "y_t"]
    model["cel_mean_yt"] = float(cel.mean()) if len(cel) else np.nan
    X, Y, G = [], [], []
    for _, r in tr.iterrows():
        o = P._p2(model, r)
        if np.isfinite(o["pred"]):
            X.append(E.p3_design(r, o, r.y_cel_t / model["cel_mean_yt"], r.isr, r.cls))
            Y.append(np.log(r.ystar / o["pred"]))
            G.append(r.lab)
    X, Y, G = np.array(X, float), np.array(Y), np.array(G)
    model["impute"] = np.nanmean(X, axis=0)
    X = np.where(np.isfinite(X), X, model["impute"])
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    if reg == "ols":
        model.update(reg=LinearRegression().fit(Z, Y), mu=mu, sd=sd)
        return model
    gkf = GroupKFold(n_splits=min(5, len(np.unique(G))))
    cv = []
    for a in P.ALPHAS:
        err = []
        for itr, ite in gkf.split(Z, Y, G):
            mm = Ridge(alpha=a).fit(Z[itr], Y[itr])
            err.append(np.mean(np.abs(mm.predict(Z[ite]) - Y[ite])))
        cv.append(np.mean(err))
    model.update(reg=Ridge(alpha=P.ALPHAS[int(np.argmin(cv))]).fit(Z, Y), mu=mu, sd=sd)
    return model


def predict(model, df):
    out = []
    for _, r in df.iterrows():
        o2 = P._p2(model, r)
        p2 = o2["pred"]
        rel = r.y_cel_t / model["cel_mean_yt"]
        p3 = np.nan
        if np.isfinite(p2):
            x = np.array(E.p3_design(r, o2, rel, r.isr, r.cls), float)
            x = np.where(np.isfinite(x), x, model["impute"])
            p3 = p2 * float(np.exp(model["reg"].predict(((x - model["mu"]) / model["sd"])[None])[0]))
        p1 = P._p1(model, r)
        locked = next((v for v in (p3, p2, p1, E.p0(r)) if np.isfinite(v) and v > 0), np.nan)
        out.append(dict(lab=r.lab, ystar=r.ystar, cls=r.cls, P2=p2, locked=locked,
                        at_bound=o2["at_bound"], fallback=int(not np.isfinite(p3))))
    return pd.DataFrame(out)


def main():
    df, curves = pickle.load(open(ROOT / "03_outputs_v2" / "iis" / "iis_cases.pkl", "rb"))
    d = df[df.day == 10]
    rows = []
    for mult, reg in [(1.1, "ridge"), (1.05, "ridge"), (1.2, "ridge"), (1.5, "ridge"), (3.0, "ridge"), (1.1, "ols")]:
        preds = []
        for lab in sorted(d.lab.unique()):
            m = fit(d[d.lab != lab], curves, 10, mult, reg)
            preds.append(predict(m, d[(d.lab == lab) & (d.status == "validated")]))
        p = pd.concat(preds)
        res = dict(mult=mult, reg=reg, at_bound=float(p.at_bound[np.isfinite(p.P2)].mean()))
        for col in ("P2", "locked"):
            q = p[np.isfinite(p[col]) & (p[col] > 0)]
            per = np.abs(np.log(q[col] / q.ystar)).groupby(q.lab).mean()
            lo, hi = boot(per)
            res.update({f"{col}_male": per.mean(), f"{col}_lo": lo, f"{col}_hi": hi, f"{col}_n": len(q)})
        rows.append(res)
        print(res)
    pd.DataFrame(rows).to_csv(OUT / "model_settings_day10.csv", index=False)


if __name__ == "__main__":
    main()
