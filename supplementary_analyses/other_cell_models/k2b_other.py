"""K2b (supplementary): P6, P7 (Panasonic NCA) and L4 (A123 LFP) scored with the final predictor Ls trained on the
three benchmark cells, V301 protocol (one s0 by the V286 rule, FIX and per-cell C0, groups (cell, set, direction,
temperature, horizon) with n >= 3). Writes only to ./out_k2b_other."""
import os, sys, json
from pathlib import Path
EXP = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
OUT = Path(__file__).resolve().parent / "out_k2b_other"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP)); os.chdir(EXP)
import numpy as np, pandas as pd
import specaudit_v287 as SA
import s5_v286 as S6
import othercells_v301 as OC
for m in (SA.CV, S6.CV):
    m.TMP = OUT / "tmp"
S6.OUT = OUT; OC.OUT = OUT
V2, V5, I6, CV, A4 = SA.V2, SA.V5, SA.I6, SA.CV, SA.A4
FLAGS = dict(R12=True, L1=True, S1=True, S2=True)

Bm = V5.load(); src = I6.sources(); J = SA.bench_J(Bm)
X = SA.build("Ls", src, Bm, **FLAGS)
F, _ = SA.spliced_relax(src[1]); D = CV.table_from("Ls", src[0], F, src[2], src[3])
Xn = OC.load_new(EXP / "othercells_v301" / "out_final")
with SA.flags(**FLAGS):
    C5, _ = S6.build_B(D, Xn)
s0, cal = S6.s0_S5(C5, X["C"], Bm)
cen = np.exp(C5.set_index("row_id").m.reindex(Xn.row_id).to_numpy())
Jn = Xn[["row_id", "cell", "set", "direction", "temp_C", "horizon_s", "tkey"]].assign(truth=Xn.truth_power_W.to_numpy(), central=np.nan_to_num(cen, nan=0.0))
print("rows", len(Jn), "missing centres", int((~np.isfinite(cen)).sum()), "s0", s0)


def run(tau):
    st, _ = (s0, None) if tau == 0.05 else (None, None)
    S6.TAU = tau; s, _ = S6.s0_S5(C5, X["C"], Bm); S6.TAU = 0.05
    fx = s * Jn.central.to_numpy(); ad = np.full(len(Jn), np.nan)
    for c, g in Jn.groupby("cell"):
        ad[Jn.index.get_indexer(g.index)] = S6.adapt1(g.reset_index(drop=True), s, A4.GAMMA, tau, "cell")[0]
    return s, fx, ad


def score(req):
    r = req / Jn.truth.to_numpy(); e = r > 1 + 1e-9; u = np.minimum(r, 1)
    G = pd.DataFrame({"cell": Jn.cell, "set": Jn.set, "g": Jn.direction + "|" + Jn.temp_C.astype(str) + "|" + Jn.horizon_s.map(lambda h: f"{h:g}"), "e": e, "u": u}) \
        .groupby(["cell", "set", "g"]).agg(n=("e", "size"), k=("e", "sum"), med=("u", "median")).reset_index()
    G = G[G.n >= 3]; G["joint"] = (G.med >= 0.8 - 1e-12) & (G.k / G.n <= 0.1 + 1e-12)
    out = dict(exceed_pct=round(100 * e.mean(), 2), util_pct=round(100 * np.median(u), 1),
               main=f"{int(G[G.set == 'main'].joint.sum())}/{int((G.set == 'main').sum())}", all=f"{int(G.joint.sum())}/{len(G)}")
    for c in ("P6", "P7", "L4"):
        m = Jn.cell.to_numpy() == c; out[f"exceed_pct_{c}"] = round(100 * e[m].mean(), 2)
    return out, G


rows, sw = [], []
s, fx, ad = run(0.05)
for pol, req in (("FIX", fx), ("C0", ad)):
    o, G = score(req); rows.append(dict(policy=pol, s0=s, **o)); G.assign(policy=pol).to_csv(OUT / f"groups_{pol}.csv", index=False)
for tau in np.round(np.arange(0.0, 0.2001, 0.0125), 4):
    s, fx, ad = run(float(tau))
    for pol, req in (("FIX", fx), ("C0", ad)):
        o, _ = score(req); sw.append(dict(tau=float(tau), policy=pol, s0=s, **o))
T = pd.DataFrame(rows); S = pd.DataFrame(sw)
r = np.log(Jn.central / Jn.truth)
OL = pd.DataFrame([dict(cell=c, set=st, direction=d, n=len(g), q50=float(np.median(r[g.index])), abs_q50=float(np.median(np.abs(r[g.index]))))
                   for (c, st, d), g in Jn.groupby(["cell", "set", "direction"])])
T.to_csv(OUT / "summary_tau5.csv", index=False); S.to_csv(OUT / "tau_sweep.csv", index=False); OL.to_csv(OUT / "open_loop.csv", index=False)
Jn.to_csv(OUT / "rows.csv", index=False)
pd.set_option("display.width", 220)
print(T.to_string(index=False)); print(OL.round(3).to_string(index=False))
S["dev"] = (S.exceed_pct - 100 * S.tau).abs(); print(S.groupby("policy").dev.mean().round(2).to_string())
print(S[["tau", "policy", "exceed_pct", "util_pct", "main", "all"]].to_string(index=False))
