"""K4a: offline HPPC-parameter ECM comparator (PROTOCOL.md in this folder).

usage: python run_offline_ecm.py <project root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
HERE = ROOT / "outputs/analysis_20261203/K4a_offline_ecm"
TABDIR = ROOT / "outputs/analysis_20261203/server_ecm_tables"
CELLS = ("A1", "A17", "B")
GRID = np.round(np.arange(0.20, 1.5001, 0.01), 2)
VLIM = {"discharge": 2.55, "charge": 4.15}
IMAX = {"discharge": 30.0, "charge": 15.0}
REL = 1e-9

TAB = pd.read_csv(TABDIR / "samsung30t.csv"); TAB["c_rate"] = TAB.c_rate.round(2)
OCV = pd.read_csv(TABDIR / "samsung30t_ocv.csv")
TEMPS = np.array(sorted(TAB.T_nominal_C.unique()), float)
CAP = float(TAB.capacity_Ah.iloc[0])


def soc_from_v(T, v):
    t = min(OCV.T_nominal_C.unique(), key=lambda x: abs(x - T))
    q = OCV[OCV.T_nominal_C == t].sort_values("ocv_V")
    return float(np.interp(v, q.ocv_V.to_numpy(), q.soc.to_numpy()))


def r_at_temp(t, d, soc, I, h):
    q = TAB[(TAB.T_nominal_C == t) & (TAB.direction == d)]
    if not len(q):
        return np.nan
    cr = abs(I) / CAP; out = []
    for c in sorted(q.c_rate.unique()):
        s = q[q.c_rate == c].sort_values("soc")
        if len(s) < 2:
            continue
        g = lambda col: float(np.interp(soc, s.soc, s[col]))
        out.append((c, g("R0_ohm") + g("R1_ohm") * (1 - np.exp(-h / max(g("tau1_s"), 1e-6)))
                    + g("R2_ohm") * (1 - np.exp(-h / max(g("tau2_s"), 1e-6)))))
    if not out:
        return np.nan
    cs = np.array([c for c, _ in out]); Rs = np.array([R for _, R in out])
    return float(np.exp(np.interp(np.log(np.clip(cr, cs.min(), cs.max())), np.log(cs), np.log(Rs))))


def r_table(T, d, soc, I, h):
    """log R linear in 1/T between the bracketing table temperatures, clamped at the ends"""
    T = float(np.clip(T, TEMPS.min(), TEMPS.max()))
    hi = TEMPS[np.searchsorted(TEMPS, T)] if T < TEMPS.max() else TEMPS.max()
    lo = TEMPS[TEMPS <= T].max()
    if lo == hi:
        return r_at_temp(lo, d, soc, I, h)
    a, b = r_at_temp(lo, d, soc, I, h), r_at_temp(hi, d, soc, I, h)
    if not (np.isfinite(a) and np.isfinite(b)):
        return a if np.isfinite(a) else b
    x, x0, x1 = 1 / (T + 273.15), 1 / (lo + 273.15), 1 / (hi + 273.15)
    w = (x - x0) / (x1 - x0)
    return float(np.exp((1 - w) * np.log(a) + w * np.log(b)))


def solve(T, d, vpre, h, c):
    soc = soc_from_v(T, vpre); vl, im = VLIM[d], IMAX[d]; I = 0.5 * im
    head = abs(vpre - vl)
    for _ in range(30):
        R = r_table(T, d, soc, I, h)
        if not np.isfinite(R) or R <= 0:
            return np.nan
        I = 0.5 * I + 0.5 * min(head / (R * c), im)
    return float(vl * I)


# ---------------------------------------------------------------- inputs
F4 = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv")
FE = pd.read_csv(ROOT / "comparisons/20261014_baseline_pilot/sources/specaudit_v287/feats_fixed.csv")
Q = F4[["row_id", "cell", "order", "direction", "temp_C", "horizon_s", "truth"]].merge(
    FE[["row_id", "V_pre", "T_pre_raw", "prev_R10", "prev_I_last", "prev_Vpre"]], on="row_id", how="left", validate="1:1")
assert len(Q) == 672 and Q.V_pre.notna().all() and Q.T_pre_raw.notna().all()
Q = Q.sort_values(["cell", "order"]).reset_index(drop=True)
Q["group"] = Q.cell + "|" + Q.direction + "|" + Q.temp_C.astype(str) + "|" + Q.horizon_s.astype(float).map(lambda x: f"{x:g}")

pT, pTC, cs = [], [], []
for r in Q.itertuples():
    pT.append(solve(r.T_pre_raw, r.direction, r.V_pre, r.horizon_s, 1.0))
    c = np.nan
    if np.isfinite(r.prev_R10) and np.isfinite(r.prev_I_last) and np.isfinite(r.prev_Vpre):
        Rt = r_table(r.T_pre_raw, r.direction, soc_from_v(r.T_pre_raw, r.prev_Vpre), abs(r.prev_I_last), 10.0)
        c = r.prev_R10 / Rt if np.isfinite(Rt) and Rt > 0 else np.nan
    cs.append(c)
    pTC.append(solve(r.T_pre_raw, r.direction, r.V_pre, r.horizon_s, c if np.isfinite(c) else 1.0))
Q["p_ECM_T"], Q["p_ECM_TC"], Q["c"] = pT, pTC, cs


# ---------------------------------------------------------------- scale rule, adaptation, scoring
def choose(p, y, tau):
    p, y = np.asarray(p, float), np.asarray(y, float); ok = np.isfinite(p) & (p > 0); p, y = p[ok], y[ok]
    best, floor = 0.20, True
    for s in GRID:
        if np.mean(s * p > y + 1e-9) <= tau:
            best, floor = float(s), False
    return best, floor


def requests(col, tau, gamma=0.05, tau_star=None):
    tau_star = tau if tau_star is None else tau_star
    s0 = {c: choose(Q.loc[Q.cell != c, col], Q.loc[Q.cell != c, "truth"], tau) for c in CELLS}
    cen = np.nan_to_num(Q[col].to_numpy(float), nan=0.0); cen[cen < 0] = 0.0
    fixed = Q.cell.map({c: v[0] for c, v in s0.items()}).to_numpy() * cen
    st, ad = {}, []
    for c, p, y in zip(Q.cell, cen, Q.truth):
        if c not in st:
            st[c] = np.log(s0[c][0])
        q = np.exp(st[c]) * p if p > 0 else 0.0
        e = 1.0 if q / y > 1 + REL else 0.0
        st[c] = float(np.clip(st[c] + gamma * (tau_star - e), np.log(0.20), np.log(1.50))); ad.append(q)
    return fixed, np.array(ad), s0


def score(req, label):
    r = req / Q.truth.to_numpy(); exc = r > 1 + REL; u = np.minimum(r, 1.0)
    G = pd.DataFrame({"group": Q.group, "exc": exc, "u": u}).groupby("group").agg(n=("exc", "size"), k=("exc", "sum"), med=("u", "median"))
    joint = (G.med >= 0.80 - 1e-12) & (G.k / G.n <= 0.10 + 1e-12); strict = (G.med >= 0.80 - 1e-12) & (G.k == 0)
    return dict(config=label, exceed=int(exc.sum()), exceed_pct=round(100 * exc.mean(), 2),
                median_util_pct=round(100 * np.median(u), 2), joint=int(joint.sum()), strict=int(strict.sum()),
                **{f"exceed_pct_{c}": round(100 * exc[Q.cell.to_numpy() == c].mean(), 2) for c in CELLS}), G.assign(joint=joint, strict=strict)


rows, groups, diag = [], [], []
for col in ("p_ECM_T", "p_ECM_TC"):
    fx, ad, s0 = requests(col, 0.05)
    for pol, req in (("fixed", fx), ("adaptive", ad)):
        sm, G = score(req, f"{col[2:]} {pol}")
        sm["s0"] = {c: v[0] for c, v in s0.items()}; sm["s0_floor"] = {c: v[1] for c, v in s0.items()}
        rows.append(sm); groups.append(G.reset_index().assign(config=sm["config"]))
    for (c, d), g in Q.groupby(["cell", "direction"]):
        ratio = g[col] / g.truth
        diag.append(dict(method=col[2:], cell=c, direction=d, n=len(g), finite=int(np.isfinite(ratio).sum()),
                         ratio_q05=ratio.quantile(0.05), ratio_q50=ratio.median(), ratio_q95=ratio.quantile(0.95),
                         abs_med_pct=100 * (ratio - 1).abs().median()))
T = pd.DataFrame(rows); D = pd.DataFrame(diag)
# local predictors for reference, same scoring
lp_fixed = Q.cell.map(Q.groupby("cell").order.size() * 0 + pd.Series({"A1": 0.76, "A17": 0.82, "B": 0.90})).to_numpy()
ref_fx = np.nan_to_num(F4.set_index("row_id").loc[Q.row_id, "central"].to_numpy(float), nan=0) * Q.cell.map({"A1": 0.76, "A17": 0.82, "B": 0.90}).to_numpy()
ref_ad = F4.set_index("row_id").loc[Q.row_id, "request"].to_numpy(float)
T = pd.concat([T, pd.DataFrame([score(ref_fx, "local predictors fixed (manuscript)")[0], score(ref_ad, "local predictors adaptive (manuscript)")[0]])], ignore_index=True)

# target sweep (calibration curve) for the two ECM variants
sweep = []
for col in ("p_ECM_T", "p_ECM_TC"):
    for tau in np.round(np.arange(0, 0.2001, 0.0025), 4):
        fx, ad, _ = requests(col, float(tau))
        for pol, req in (("fixed", fx), ("adaptive", ad)):
            sm, _ = score(req, pol)
            sweep.append(dict(method=col[2:], policy=pol, tau=tau, exceed_pct=sm["exceed_pct"], util_pct=sm["median_util_pct"], joint=sm["joint"], strict=sm["strict"]))
S = pd.DataFrame(sweep)
S["abs_dev_pp"] = (S.exceed_pct - 100 * S.tau).abs()

Q.to_csv(HERE / "predictions.csv", index=False)
T.to_csv(HERE / "summary_tau5.csv", index=False)
pd.concat(groups).to_csv(HERE / "groups_tau5.csv", index=False)
D.to_csv(HERE / "open_loop_ratio.csv", index=False)
S.to_csv(HERE / "tau_sweep.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(T.to_string(index=False)); print()
print(D.round(3).to_string(index=False)); print()
print("c (prev-pulse correction) median by cell/direction:"); print(Q.groupby(["cell", "direction"]).c.describe()[["count", "50%", "min", "max"]].round(3).to_string()); print()
print(S.groupby(["method", "policy"]).abs_dev_pp.mean().round(2).to_string())
print(S[(S.tau >= 0.02) & (S.tau <= 0.10)].groupby(["method", "policy"])[["joint", "strict"]].max().to_string())
