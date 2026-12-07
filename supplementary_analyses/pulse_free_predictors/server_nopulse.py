"""M1b. Local predictors without any preceding-pulse input (prev_* and prev2_* relax features removed for every row).

Every query then falls under the first-query rules, whose models are fitted on all rows without the preceding-pulse
features. Everything else (regions, calibration protocol, adaptation, scoring) is the reported configuration Ls.
Uses the modules of experiments/unseen_cell_sop_20260914 read-only; writes ./out_nopulse."""
import json
import os
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
OUT = Path(__file__).resolve().parent / "out_nopulse"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP)); os.chdir(EXP)
import numpy as np
import pandas as pd
import specaudit_v287 as SA

SA.CV.TMP = OUT / "tmp"
V5, I6 = SA.V5, SA.I6
FLAGS = dict(R12=True, L1=True, S1=True, S2=True)
Bm = V5.load(); src = I6.sources(); J = SA.bench_J(Bm)

# reference: the reported configuration
X0 = SA.build("Ls", src, Bm, **FLAGS)
b0, ad, sc, Jc0 = SA.requests_all(X0, J, SA.TAU)
print("Ls check: scales", {c: v["scale"] for c, v in sc.items()}, "AD exceed", int((ad / J.truth.to_numpy() > 1 + 1e-9).sum()), flush=True)

orig = SA.spliced_relax


def no_pulse(F0):
    F, info = orig(F0)
    cols = [c for c in F.columns if c.startswith("prev_") or c.startswith("prev2_")]
    for c in cols:
        F[c] = np.nan if F[c].dtype != object else None
    info["removed_columns"] = cols
    print("removed preceding-pulse columns:", len(cols), cols[:12], flush=True)
    return F, info


SA.spliced_relax = no_pulse
X1 = SA.build("Ls_nopulse", src, Bm, **FLAGS)
SA.spliced_relax = orig

rows, res = [], {}
for name, X in (("Ls", X0), ("Ls_nopulse", X1)):
    Jc = J.copy(); Jc["central"] = SA.central_own(X, J)
    m = Jc.central > 0
    r = Jc.truth[m] / Jc.central[m]
    res[name] = dict(missing_centres=int((~m).sum()), mare=float(np.median(np.abs(1 / r - 1))),
                     by_cell_dir={f"{c} {d}": float(np.median(np.abs(1 / g - 1))) for (c, d), g in r.groupby([Jc.evaluation_group[m], Jc.direction[m]])})
    for tau in np.round(np.arange(0.0, 0.20001, 0.0025), 4):
        b0t, sct = SA.requests_B0(X, float(tau), J)
        adt = SA.A4.adapt(Jc, {c: sct[c]["scale"] for c in SA.CELLS}, SA.A4.GAMMA, float(tau), "cell")[0]
        for pol, req in (("fixed", b0t), ("adapted", adt)):
            sm, G = SA.score(J, req)
            rr = req / J.truth.to_numpy()
            rows.append(dict(config=name, tau_pct=round(100 * tau, 2), policy=pol, exceed_pct=100 * float(np.mean(rr > 1 + 1e-9)),
                             median_util_pct=100 * float(np.median(np.minimum(rr, 1.0))), joint=int(G["passed"].sum()),
                             strict=int(G["pass_original"].sum()),
                             s0="/".join(f"{sct[c]['scale']:.2f}" for c in SA.CELLS)))
    Jc.assign(cfg=name)[["row_id", "evaluation_group", "direction", "truth", "central"]].to_csv(OUT / f"centres_{name}.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "sweep.csv", index=False)
json.dump(res, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
d = pd.DataFrame(rows)
print(d[d.tau_pct == 5.0].to_string(index=False))
for (cfg, pol), g in d.groupby(["config", "policy"]):
    print(cfg, pol, "mean abs dev", round((g.exceed_pct - g.tau_pct).abs().mean(), 2))
