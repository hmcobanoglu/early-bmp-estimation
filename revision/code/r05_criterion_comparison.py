"""BMP and test duration at the 0.5% net 3 d criterion compared with 1% net 3 d
(accepted conditions of the 2016-2018 study; both from the biogas package).

Run after r00_ystar_0p5_iis.R: python -I revision/code/r05_criterion_comparison.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision" / "outputs"
o = pd.read_csv(OUT / "iis_ystar_0p5_bottles.csv")
g = (o.groupby(["test.id", "cond"]).agg(y05=("cvCH4", "mean"), t05=("time.d", "max"), rr05=("rrvCH4", "max"))
     .reset_index().rename(columns={"test.id": "test", "cond": "material"}))
ref = pd.read_csv(ROOT / "03_outputs_v2" / "iis" / "iis_references.csv")
m = ref[ref.status == "validated"].merge(g, on=["test", "material"])
m["complete05"] = m.rr05 < 0.5
m["cls"] = m.material.str.split("|").str[0].map({"CEL": "cellulose", "SA": "feed", "SB": "feed", "SC": "feed", "SD": "straw"})
c = m[m.complete05]
c = c.assign(ratio=c.y05 / c.ystar, extra=c.t05 - c.tstar)
s = c.groupby("cls").agg(n=("ratio", "size"), ratio_med=("ratio", "median"), extra_med=("extra", "median"),
                         extra_q25=("extra", lambda x: x.quantile(.25)), extra_q75=("extra", lambda x: x.quantile(.75)))
s.loc["all"] = [len(c), c.ratio.median(), c.extra.median(), c.extra.quantile(.25), c.extra.quantile(.75)]
s["n_accepted"] = list(m.groupby("cls").size()) + [len(m)]
s.to_csv(OUT / "criterion_0p5_vs_1p.csv")
print(s.round(3))
