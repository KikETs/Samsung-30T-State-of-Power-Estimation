"""M3. Eq. (1) against alternative online calibration rules on the benchmark cells and the external cell S5.

Binary-feedback rules (deployable: they use only whether each request exceeded):
  FIXED   s = s0
  EQ1     log s += gamma (tau - e), gamma = 0.05, clipped to [0.20, 1.50]             (the paper)
  LIN     s += eta (tau - e), eta = 0.05 in scale units, same clip                     (ACI on a linear scale)
  ABS     p = s0 p_hat + b, b += eta_W (tau - e), eta_W = 0.05 x median calibration request (W), p >= 0
                                                                                        (ACI on an additive margin)
  DECAY   log s += gamma_k (tau - e), gamma_k = 0.05 (k / 10)^-0.6, same clip         (Robbins-Monro step schedule)
Reference-using rules (not available from the limiter; they need the reference SOP of past queries):
  DTACI   expert aggregation over log-scale experts with gamma in {0.005, 0.01, 0.02, 0.05, 0.1, 0.2},
          exponential weights on the pinball loss of log(y / p_hat) (Gibbs and Candes, dynamically tuned ACI)
  WIN     s = tau quantile rule of the grid on the last 30 ratios y / p_hat of the cell (s0 until 30 are available)
  WIN10   as WIN, with a reference only at every tenth query (periodic pulse characterisation)
Each rule keeps one state per cell, starts from s0(tau) of the calibration rule of Section 2.5, and uses tau* = tau.
Usage: python run_online_alternatives.py <project root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
A = ROOT / "outputs/analysis_20261203"
GRID = np.round(np.arange(0.20, 1.5001, 0.01), 2)
LO, HI = np.log(0.20), np.log(1.50)
TOL = 1e-9
GAMMA = 0.05
TAUS = np.round(np.arange(0.0, 0.20001, 0.0025), 4)        # 81 targets as in the paper
RULES = ["FIXED", "EQ1", "LIN", "ABS", "DECAY", "DTACI", "WIN", "WIN10"]


def s0_rule(p, y, tau):
    ok = [s for s in GRID if np.mean(s * p > y + TOL) <= tau + 1e-12]
    return max(ok) if ok else 0.20


def run_cell(rule, phat, y, s0, tau, eta_w):
    """Requests of one cell in processing order."""
    n = len(phat)
    req = np.zeros(n)
    th, b = np.log(s0), 0.0
    s_lin = s0
    gam = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    th_e = np.full(len(gam), np.log(s0)); w = np.ones(len(gam)) / len(gam)
    I = 100; sig = 1 / (2 * I)
    a = max(tau, 1e-3)
    eta_dt = np.sqrt(3 / I) * np.sqrt((np.log(len(gam) * I) + 2) / ((1 - a) ** 2 * a ** 3))
    eta_dt = min(eta_dt, 50.0)
    hist = []
    for k in range(n):
        has = phat[k] > 0
        if rule == "FIXED":
            p = s0 * phat[k]
        elif rule in ("EQ1", "DECAY"):
            p = np.exp(th) * phat[k]
        elif rule == "LIN":
            p = s_lin * phat[k]
        elif rule == "ABS":
            p = max(s0 * phat[k] + b, 0.0) if has else 0.0
        elif rule == "DTACI":
            p = np.exp(np.dot(w, th_e)) * phat[k]
        else:  # WIN, WIN10
            if len(hist) >= 30:
                r = np.array(hist[-30:])
                ok = [s for s in GRID if np.mean(s > r * (1 + TOL)) <= tau + 1e-12]
                s = max(ok) if ok else 0.20
            else:
                s = s0
            p = s * phat[k]
        req[k] = p
        e = float(p / y[k] > 1 + TOL)
        if rule == "EQ1":
            th = np.clip(th + GAMMA * (tau - e), LO, HI)
        elif rule == "DECAY":
            g = GAMMA * ((k + 1) / 10) ** -0.6
            th = np.clip(th + g * (tau - e), LO, HI)
        elif rule == "LIN":
            s_lin = float(np.clip(s_lin + GAMMA * (tau - e), 0.20, 1.50))
        elif rule == "ABS":
            b = b + eta_w * (tau - e)
        elif rule == "DTACI" and has:
            r = np.log(y[k] / phat[k])
            e_j = (th_e > r + np.log1p(TOL)).astype(float)
            loss = (r - th_e) * (tau - (r < th_e))
            w = w * np.exp(-eta_dt * loss); w = w / w.sum(); w = (1 - sig) * w + sig / len(w)
            th_e = np.clip(th_e + gam * (tau - e_j), LO, HI)
        elif rule in ("WIN", "WIN10") and has:
            if rule == "WIN" or k % 10 == 0:
                hist.append(y[k] / phat[k])
    return req


def evaluate(df, req):
    r = req / df["truth"].to_numpy()
    exc = r > 1 + TOL
    util = np.minimum(r, 1.0)
    out = {"exceed_pct": 100 * exc.mean(), "median_util_pct": 100 * np.median(util)}
    if "group" in df:
        g = pd.DataFrame({"g": df["group"].to_numpy(), "e": exc, "u": util}).groupby("g").agg(nq=("e", "size"), nx=("e", "sum"), mu=("u", "median"))
        out["joint"] = int(((g.mu >= 0.80 - 1e-12) & (g.nx / g.nq <= 0.10 + 1e-12)).sum())
        out["strict"] = int(((g.mu >= 0.80 - 1e-12) & (g.nx == 0)).sum())
    for c in df["cell"].unique():
        m = (df["cell"] == c).to_numpy()
        out[f"exceed_pct_{c}"] = 100 * exc[m].mean()
    return out


# ------------------------------------------------------------------ benchmark cells
q = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv").sort_values(["cell", "order"]).reset_index(drop=True)
q["group"] = q["cell"] + "|" + q["direction"] + "|" + q["temp_C"].astype(str) + "|" + q["horizon_s"].astype(float).map(lambda x: f"{x:g}")
q["phat"] = np.where(np.isfinite(q["central"]) & (q["central"] > 0), q["central"], 0.0)
cal = pd.read_csv(A / "server_v287/calibration_sets_Ls.csv")
calp = {c: (g.p.to_numpy(), g.y.to_numpy()) for c, g in cal.groupby("eval_cell")}

# ------------------------------------------------------------------ external cell S5
s5 = pd.read_csv(A / "K2b_external_S5/S5_rows_Ls_final.csv").sort_values("tkey").reset_index(drop=True)
s5["cell"] = "S5"
s5["phat"] = np.nan_to_num(s5["central"].to_numpy(float), nan=0.0)
loco = pd.read_csv(A / "server_v287/requests_Ls.csv")
m = np.isfinite(loco.central) & (loco.central > 0)
calp_s5 = (loco.central[m].to_numpy(), loco.truth[m].to_numpy())

rows = []
for dname, df, cals in (("benchmark", q, calp), ("S5", s5, {"S5": calp_s5})):
    for tau in TAUS:
        s0 = {c: s0_rule(*cals[c], tau) for c in cals}
        for rule in RULES:
            req = np.zeros(len(df))
            for c, idx in df.groupby("cell").groups.items():
                idx = np.asarray(idx)
                eta_w = GAMMA * np.median(s0[c] * cals[c][0])
                req[idx] = run_cell(rule, df["phat"].to_numpy()[idx], df["truth"].to_numpy()[idx], s0[c], tau, eta_w)
            ev = evaluate(df.drop(columns=["group"]) if dname == "S5" and "group" in df else df, req)
            rows.append({"data": dname, "tau_pct": round(100 * tau, 2), "rule": rule, **{k: round(v, 4) for k, v in ev.items()}})
res = pd.DataFrame(rows)
res.to_csv(OUT / "sweep.csv", index=False)

# checks against the manuscript
b5 = res[(res.data == "benchmark") & (res.tau_pct == 5.0)].set_index("rule")
s55 = res[(res.data == "S5") & (res.tau_pct == 5.0)].set_index("rule")
checks = {"EQ1 benchmark exceed 4.17": round(b5.loc["EQ1", "exceed_pct"], 2), "EQ1 joint 11": b5.loc["EQ1", "joint"],
          "FIXED benchmark exceed 1.04": round(b5.loc["FIXED", "exceed_pct"], 2), "FIXED joint 8": b5.loc["FIXED", "joint"],
          "EQ1 S5 exceed 8.44": round(s55.loc["EQ1", "exceed_pct"], 2), "FIXED S5 exceed 18.83": round(s55.loc["FIXED", "exceed_pct"], 2)}
print("checks", checks)

summ = []
for (dname, rule), g in res.groupby(["data", "rule"]):
    dev = (g["exceed_pct"] - g["tau_pct"]).abs()
    g5 = g[g.tau_pct == 5.0].iloc[0]
    rec = {"data": dname, "rule": rule, "mean_abs_dev_pp": round(dev.mean(), 2), "max_abs_dev_pp": round(dev.max(), 2),
           "exceed_pct_tau5": g5["exceed_pct"], "median_util_pct_tau5": g5["median_util_pct"]}
    if dname == "benchmark":
        rec.update(joint_tau5=g5["joint"], strict_tau5=g5["strict"], joint_range_tau4to6=f"{int(g[(g.tau_pct >= 4) & (g.tau_pct <= 6)].joint.min())}-{int(g[(g.tau_pct >= 4) & (g.tau_pct <= 6)].joint.max())}",
                   cells_tau5=f"{g5['exceed_pct_A1']:.2f}/{g5['exceed_pct_A17']:.2f}/{g5['exceed_pct_B']:.2f}")
    summ.append(rec)
S = pd.DataFrame(summ)
S["order"] = S["rule"].map({r: i for i, r in enumerate(RULES)})
S = S.sort_values(["data", "order"]).drop(columns="order")
S.to_csv(OUT / "summary.csv", index=False)
print(S.to_string(index=False))
(OUT / "checks.json").write_text(json.dumps({k: float(v) for k, v in checks.items()}, indent=1), encoding="utf-8")
