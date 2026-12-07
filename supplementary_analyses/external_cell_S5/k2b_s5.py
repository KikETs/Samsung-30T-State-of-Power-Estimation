"""K2b: S5 (RPCWBY Test#3, same cell model, earlier campaign) scored with the final predictor Ls (V287 fixes) trained on
the three benchmark cells only, V286 part_B protocol (s0 by the V273 rule extended to a fourth cell, FIX / C0 / C1).
Runs inside the overlay copy; writes only to ./out_k2b."""
import os, sys, json
from pathlib import Path
EXP = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
OUT = Path(__file__).resolve().parent / "out_k2b"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP)); os.chdir(EXP)
import numpy as np, pandas as pd
import specaudit_v287 as SA
import s5_v286 as S6
SA.CV.TMP = OUT / "tmp"; S6.CV.TMP = OUT / "tmp"; S6.OUT = OUT
V2, V5, I6, CV = SA.V2, SA.V5, SA.I6, SA.CV
FLAGS = dict(R12=True, L1=True, S1=True, S2=True)

Bm = V5.load(); src = I6.sources(); J = SA.bench_J(Bm)
X = SA.build("Ls", src, Bm, **FLAGS)                      # LOCO centres of the final predictor on the 672 rows
b0, ad, sc, _ = SA.requests_all(X, J, SA.TAU)
print("three-cell check: scales", {c: v["scale"] for c, v in sc.items()}, "AD exceed", int((ad / J.truth.to_numpy() > 1 + 1e-9).sum()))

F, _ = SA.spliced_relax(src[1])                            # R12 features for the Samsung rows
D = CV.table_from("Ls", src[0], F, src[2], src[3])
res, Gs = {}, []
for anchor in ("out_final", "out_first"):
    S6.XD = EXP / "anchorfix_v297" / anchor
    X5 = S6.s5_rows((2, 10))
    with SA.flags(**FLAGS):
        C5, TH5 = S6.build_B(D, X5)
    s0, cal = S6.s0_S5(C5, X["C"], Bm); J5 = S6.S5_J(X5, C5)
    name = "Ls_" + anchor.replace("out_", "")
    r = res[name] = dict(rows=int(len(J5)), rows_by_set={k: int(v) for k, v in J5.groupby("set").size().items()},
                         missing_central=int((~np.isfinite(J5.central)).sum()), s0=cal,
                         open_loop={f"{st} {d}": S6.stats(g.dropna(subset=["central"])) for (st, d), g in J5.groupby(["set", "direction"])})
    cen = np.nan_to_num(J5.central.to_numpy(float), nan=0.0); J5 = J5.assign(central=cen)
    for pol, unit in (("FIX", None), ("C0", "cell"), ("C1", "dir")):
        req = s0 * cen if unit is None else S6.adapt1(J5, s0, SA.A4.GAMMA, SA.A4.TAU, unit)[0]
        sm, G = S6.score_S5(J5, req); r[pol] = sm; Gs.append(G.assign(arm=name, policy=pol))
        print(f"{name} {pol}: main {sm['main']['passed']}/{sm['main']['eligible']}  secondary {sm['secondary']['passed']}/{sm['secondary']['eligible']}  "
              f"all {sm['all']['passed']}/{sm['all']['eligible']}  exceed {sm['exceed_rows']}/{sm['rows']} ({100*sm['int_rate']:.2f} %)  util {100*sm['util_q50']:.1f} %")
    up = []
    for s in V5.GRID:
        sm, _ = S6.score_S5(J5, s * cen); up.append((sm["main"]["passed"], sm["all"]["passed"], float(s), sm["int_rate"]))
    r["oracle_fixed_scale_posthoc"] = dict(main_max=max(u[0] for u in up), all_max=max(u[1] for u in up))
    # tau sweep for the calibration curve on S5 (s0 rule with each tau, adaptation target = tau)
    sw = []
    for tau in np.round(np.arange(0.0, 0.2001, 0.0125), 4):
        S6.TAU = float(tau); s0t, _ = S6.s0_S5(C5, X["C"], Bm); S6.TAU = 0.05
        fx = s0t * cen; adt = S6.adapt1(J5, s0t, SA.A4.GAMMA, float(tau), "cell")[0]
        for pol, req in (("FIX", fx), ("C0", adt)):
            sm, _ = S6.score_S5(J5, req)
            sw.append(dict(tau=float(tau), policy=pol, exceed_pct=100 * sm["int_rate"], util_pct=100 * sm["util_q50"], main=sm["main"]["passed"], all=sm["all"]["passed"]))
    pd.DataFrame(sw).to_csv(OUT / f"tau_sweep_{name}.csv", index=False)
    print(name, "s0", cal["scale"], "oracle", r["oracle_fixed_scale_posthoc"])
    print(pd.DataFrame(r["open_loop"]).T.round(3).to_string())
    J5.assign(req_FIX=s0 * cen).to_csv(OUT / f"S5_rows_{name}.csv", index=False)
pd.concat(Gs, ignore_index=True).to_csv(OUT / "groups_S5.csv", index=False)
json.dump(V2.clean(res), open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False, default=str)
