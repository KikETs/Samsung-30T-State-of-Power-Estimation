"""M1. Eq. (1) on predictors that use no preceding reference pulse.

  ECM-T  offline HPPC two-RC table of a new cell (Kollmeyer), state of charge from the rest voltage: no pulse input
  CHEN   reproduction of Chen et al.: LSTM voltage model on state of charge, temperature, and power history
Both overestimate the aged benchmark cells strongly, and in the paper their starting scales sat on the lower
clipping bound 0.20. Here the scale grid and the clipping range start at 0.20 (paper) or 0.05, so that the
adaptation can reach the scale these predictors need.
Starting scale: the rule of Section 2.5 on the predictions of the two other cells (CHEN: their leave-one-out
predictions, whose models were trained with the evaluation cell, the same information path as in the paper).
Usage: python run_pulse_free.py <project root>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
A = ROOT / "outputs/analysis_20261203"
CHEN = ROOT / ".paper_state/audits/20261011_r5_reassessment/remote_sources/experiments/unseen_cell_sop_20260914/chen_v266/rows_tau5_M.csv"
TOL, GAMMA = 1e-9, 0.05
TAUS = np.round(np.arange(0.0, 0.20001, 0.0025), 4)

q = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv").sort_values(["cell", "order"]).reset_index(drop=True)
q["group"] = q["cell"] + "|" + q["direction"] + "|" + q["temp_C"].astype(str) + "|" + q["horizon_s"].astype(float).map(lambda x: f"{x:g}")
ecm = pd.read_csv(A / "K4a_offline_ecm/predictions.csv")[["row_id", "p_ECM_T"]]
ch = pd.read_csv(CHEN)[["row_id", "central"]].rename(columns={"central": "p_CHEN"})
q = q.merge(ecm, on="row_id", how="left", validate="1:1").merge(ch, on="row_id", how="left", validate="1:1")
q["p_LOCAL"] = q["central"]
print("missing ECM", int(q.p_ECM_T.isna().sum()), "missing CHEN", int(q.p_CHEN.isna().sum()))


def grid(lo):
    return np.round(np.arange(lo, 1.5001, 0.01), 2)


def s0_rule(p, y, tau, g):
    m = np.isfinite(p) & (p > 0)
    ok = [s for s in g if np.mean(s * p[m] > y[m] + TOL) <= tau + 1e-12]
    return max(ok) if ok else g[0]


def run(col, lo, tau, unit, adapt=True):
    g = grid(lo)
    req = np.zeros(len(q)); s_used = np.zeros(len(q))
    for cell, cq in q.groupby("cell"):
        other = q[q.cell != cell]
        state = {}
        for i, row in cq.iterrows():
            key = row.direction if unit == "dir" else "all"
            if key not in state:
                cal = other if unit != "dir" else other[other.direction == row.direction]
                state[key] = np.log(s0_rule(cal[col].to_numpy(float), cal.truth.to_numpy(float), tau, g))
            ph = row[col]
            s = np.exp(state[key])
            p = s * ph if np.isfinite(ph) and ph > 0 else 0.0
            e = float(p / row.truth > 1 + TOL)
            if adapt:
                state[key] = float(np.clip(state[key] + GAMMA * (tau - e), np.log(lo), np.log(1.50)))
            req[i] = p; s_used[i] = s
    return req, s_used


def score(req):
    r = req / q.truth.to_numpy()
    exc = r > 1 + TOL; util = np.minimum(r, 1.0)
    gg = pd.DataFrame({"g": q.group, "e": exc, "u": util}).groupby("g").agg(nq=("e", "size"), nx=("e", "sum"), mu=("u", "median"))
    return dict(exceed_pct=100 * exc.mean(), median_util_pct=100 * np.median(util),
                joint=int(((gg.mu >= 0.8 - 1e-12) & (gg.nx / gg.nq <= 0.1 + 1e-12)).sum()),
                strict=int(((gg.mu >= 0.8 - 1e-12) & (gg.nx == 0)).sum()),
                **{f"exceed_pct_{c}": 100 * exc[(q.cell == c).to_numpy()].mean() for c in ("A1", "A17", "B")})


# open-loop bias of each predictor
bias = []
for col in ("p_LOCAL", "p_ECM_T", "p_CHEN"):
    for (c, d), gq in q.groupby(["cell", "direction"]):
        m = np.isfinite(gq[col]) & (gq[col] > 0)
        r = gq.truth[m] / gq[col][m]
        bias.append(dict(predictor=col, cell=c, direction=d, n=int(m.sum()), ratio_y_over_p_median=r.median(),
                         ratio_p5=r.quantile(0.05), ratio_p95=r.quantile(0.95)))
pd.DataFrame(bias).round(3).to_csv(OUT / "open_loop_ratio.csv", index=False)

rows = []
for col in ("p_LOCAL", "p_ECM_T", "p_CHEN"):
    for lo in (0.20, 0.05):
        for unit in ("cell", "dir"):
            for tau in TAUS:
                for adapt in (False, True):
                    req, s = run(col, lo, tau, unit, adapt)
                    rows.append(dict(predictor=col, lower_bound=lo, unit=unit, tau_pct=round(100 * tau, 2),
                                     policy="adapted" if adapt else "fixed", min_scale=float(s.min()),
                                     at_floor_share=float(np.mean(s <= lo + 1e-9)), **score(req)))
res = pd.DataFrame(rows).round(4)
res.to_csv(OUT / "sweep.csv", index=False)

summ = []
for key, gq in res.groupby(["predictor", "lower_bound", "unit", "policy"]):
    g5 = gq[gq.tau_pct == 5.0].iloc[0]
    summ.append(dict(zip(["predictor", "lower_bound", "unit", "policy"], key),
                     mean_abs_dev_pp=round((gq.exceed_pct - gq.tau_pct).abs().mean(), 2),
                     exceed_pct_tau5=g5.exceed_pct, median_util_pct_tau5=g5.median_util_pct, joint_tau5=g5.joint, strict_tau5=g5.strict,
                     cells_tau5=f"{g5.exceed_pct_A1:.2f}/{g5.exceed_pct_A17:.2f}/{g5.exceed_pct_B:.2f}",
                     min_scale_tau5=g5.min_scale, at_floor_share_tau5=round(g5.at_floor_share, 3)))
S = pd.DataFrame(summ)
S.to_csv(OUT / "summary.csv", index=False)
print(S.to_string(index=False))
