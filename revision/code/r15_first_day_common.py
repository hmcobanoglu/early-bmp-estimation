"""First evaluated day reaching 90% within tolerance (Table S8), with the same
laboratory bootstrap resamples used for all three tolerances of a class.

python -I revision/code/r15_first_day_common.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code_v2"))
from bmp_early import pipeline as P  # noqa: E402

REV = ROOT / "revision"
TOLS = (0.05, 0.10, 0.15)
B = 500
NAME = {"readily": "Microcrystalline cellulose", "feed": "Animal feeds", "straw": "Wheat straw"}


def share_by_day(sub, tol, method="locked"):
    out = {}
    for day in P.DAYS:
        dd = sub[sub.day == day]
        if dd.empty:
            continue
        ok = (np.abs(dd[method] / dd.ystar - 1) <= tol) & np.isfinite(dd[method])
        out[day] = ok.groupby(dd.lab).mean().mean()
    return out


def first(shares, target=0.9):
    for day in P.DAYS:
        if day in shares and shares[day] >= target:
            return day
    return None


def main():
    iis = pd.read_csv(ROOT / "03_outputs_v2" / "iis" / "iis_lolo_predictions.csv", dtype={"lab": str})
    g0 = iis[iis.status == "validated"]
    rng = np.random.default_rng(7)
    rows = []
    for cls, g in g0.groupby("cls"):
        labs = g.lab.unique()
        point = {t: first(share_by_day(g, t)) for t in TOLS}
        picks = [rng.choice(labs, len(labs), replace=True) for _ in range(B)]
        bs = {t: [] for t in TOLS}
        for pick in picks:
            sub = pd.concat([g[g.lab == l].assign(lab=f"{l}_{i}") for i, l in enumerate(pick)])
            for t in TOLS:
                bs[t].append(first(share_by_day(sub, t)))
        ts = g.drop_duplicates(["lab", "test", "material"]).tstar
        for t in TOLS:
            v = pd.Series([b if b is not None else "none" for b in bs[t]]).value_counts(normalize=True)
            p = point[t]
            rows.append(dict(cls=cls, tol=t, first_day=p if p else "none",
                             same=float(v.get(p if p else "none", 0)), none=float(v.get("none", 0)),
                             median_tstar=float(ts.median())))
    R = pd.DataFrame(rows)
    R.to_csv(REV / "outputs" / "first_day_common_draws.csv", index=False)
    print(R)
    for cls in R.cls.unique():
        n = R[R.cls == cls].sort_values("tol").none.values
        assert n[0] >= n[1] >= n[2], cls

    lines = []
    for cls in ("readily", "feed", "straw"):
        d = R[R.cls == cls].sort_values("tol")
        for j, r in enumerate(d.itertuples()):
            nm = NAME[cls] if j == 0 else ""
            fd = str(int(r.first_day)) if r.first_day != "none" else "none"
            same = f"{r.same:.2f}" if fd != "none" else "--"
            crit = f"{r.median_tstar:.1f}" if j == 0 else ""
            lines.append(f"{nm} & $\\pm${int(round(r.tol * 100))}\\% & {fd} & {same} & {r.none:.2f} & {crit}\\\\")
    f = REV / "manuscript" / "supplementary_tables.tex"
    s = f.read_text(encoding="utf-8")
    m = re.search(r"(\\label\{tab:s8\}.*?\\midrule\n)(.*?)(\\bottomrule)", s, re.S)
    s = s[:m.start(2)] + "\n".join(lines) + "\n" + s[m.end(2):]
    s = s.replace("with the share of 500 laboratory bootstrap resamples selecting the same day and selecting no day.}",
                  "with the share of 500 laboratory bootstrap resamples selecting the same day and selecting no day (the same resamples for the three tolerances of a class).}")
    f.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
