"""M2. Eq. (1) under censored feedback: driving demand that often stays below the request.

In the offline benchmark every request was tested (the reference search drove the cell to its limit).
In operation the clamp can only engage when the demand reaches the available power, so a step with
low demand returns "no intervention" whatever the request was. This script replays the 672 benchmark
queries with demand drawn from the 25 degC Mixed1-8 drive cycles of the same cell model and compares
update rules.

Each query is held for L decision steps of 1 s with its reference SOP y and prediction p_hat fixed.
At step j the request is p_j = s_j * p_hat and the demand d_j comes from consecutive seconds of a drive
cycle (discharge queries: positive power; charge queries: regenerative power), multiplied by kappa.
  delivered power = min(d_j, p_j); clamp c_j = 1[min(d_j, p_j) > y]; tested t_j = 1[d_j >= p_j and p_j > 0]
Rules:
  FULL    e_j = 1[p_j > y] at every step (offline benchmark, reference known)
  NAIVE   e_j = c_j at every step (clamp signal as is)
  GATE    update only when t_j = 1, with e_j = 1[p_j > y] (= c_j when tested)
  GATE_C  update when t_j = 1 or c_j = 1, with e_j = c_j
  FIXED   s_j = s_0
Usage: python run_censored_feedback.py <project root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
GAMMA, TAU = 0.05, 0.05
LO, HI = np.log(0.20), np.log(1.50)
TOL = 1e-9
SEEDS = 200
RULES = ["FULL", "NAIVE", "GATE", "GATE_C", "FIXED", "FULL_DIR", "GATE_DIR"]
KAPPAS = [0.5, 1.0, 2.0]
LS = [1, 10, 30]

q = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv").sort_values(["cell", "order"]).reset_index(drop=True)
q["group"] = q["cell"] + "|" + q["direction"] + "|" + q["temp_C"].astype(str) + "|" + q["horizon_s"].astype(float).map(lambda x: f"{x:g}")
S0 = q.groupby("cell")["scale"].first().to_dict()
q["phat"] = np.where(np.isfinite(q["central"]) & (q["central"] > 0), q["central"], 0.0)

drive = pd.read_csv(OUT / "drive_power_25C.csv")
traces = [g["P_W"].to_numpy() for _, g in drive.groupby("cycle")]
trace = np.concatenate(traces)            # concatenated 1 Hz power, discharge positive
NT = len(trace)


def demand(direction, starts, L, kappa):
    """(seeds, L) demand in W for one query, from consecutive seconds starting at `starts`."""
    idx = (starts[:, None] + np.arange(L)[None, :]) % NT
    p = trace[idx]
    d = np.maximum(p, 0.0) if direction == "discharge" else np.maximum(-p, 0.0)
    return kappa * d


def run(rule, kappa, L, rng):
    """Returns per-step arrays (seeds, steps) of request/truth ratio, exceedance, clamp, tested, plus groups and scales."""
    ratio_all, exc_all, clamp_all, test_all, upd_all, grp_all, s_end = [], [], [], [], [], [], {}
    base = rule.replace("_DIR", "")
    for cell, cq in q.groupby("cell", sort=True):
        state = {}
        starts = rng.integers(0, NT, size=(len(cq), SEEDS))
        for k, row in enumerate(cq.itertuples(index=False)):
            key = row.direction if rule.endswith("_DIR") else "all"
            ls = state.get(key, np.full(SEEDS, np.log(S0[cell])))
            d = demand(row.direction, starts[k], L, kappa)
            y, ph = row.truth, row.phat
            for j in range(L):
                s = np.exp(ls) if rule != "FIXED" else np.full(SEEDS, S0[cell])
                p = s * ph
                exc = p / y > 1 + TOL
                dj = d[:, j]
                clamp = np.minimum(dj, p) / y > 1 + TOL
                tested = (dj >= p) & (p > 0)
                if base == "FULL":
                    upd, e = np.ones(SEEDS, bool), exc
                elif base == "NAIVE":
                    upd, e = np.ones(SEEDS, bool), clamp
                elif base == "GATE":
                    upd, e = tested, exc
                elif base == "GATE_C":
                    upd, e = tested | clamp, clamp
                else:
                    upd, e = np.zeros(SEEDS, bool), exc
                ls = np.where(upd, np.clip(ls + GAMMA * (TAU - e), LO, HI), ls)
                ratio_all.append(p / y); exc_all.append(exc); clamp_all.append(clamp); test_all.append(tested); upd_all.append(upd)
                grp_all.append(row.group)
            state[key] = ls
        s_end[cell] = np.exp(np.mean(list(state.values()), axis=0))
    st = lambda a: np.stack(a, axis=1)
    return st(ratio_all), st(exc_all), st(clamp_all), st(test_all), st(upd_all), np.array(grp_all), s_end


def pct(a):
    a = np.asarray(a, float)
    return {"mean": float(np.mean(a)), "p2_5": float(np.percentile(a, 2.5)), "p97_5": float(np.percentile(a, 97.5))}


rows, traj = [], []
for kappa in KAPPAS:
    for L in LS:
        for rule in RULES:
            rng = np.random.default_rng(20261204)          # same demand draws for every rule
            ratio, exc, clamp, tested, upd, grp, s_end = run(rule, kappa, L, rng)
            util = np.minimum(ratio, 1.0)
            joint = np.zeros(SEEDS)
            for g in np.unique(grp):
                m = grp == g
                joint += (np.median(util[:, m], axis=1) >= 0.80 - 1e-12) & (exc[:, m].mean(axis=1) <= 0.10 + 1e-12)
            n_t = tested.sum(axis=1)
            rec = {"kappa": kappa, "L": L, "rule": rule,
                   "tested_share": pct(tested.mean(axis=1)),
                   "update_share": pct(upd.mean(axis=1)),
                   "request_exceed_pct": pct(100 * exc.mean(axis=1)),
                   "exceed_on_tested_pct": pct(100 * (exc & tested).sum(axis=1) / np.maximum(n_t, 1)),
                   "clamp_pct": pct(100 * clamp.mean(axis=1)),
                   "median_util_pct": pct(100 * np.median(util, axis=1)),
                   "joint_groups": pct(joint)}
            for c, s in s_end.items():
                rec[f"s_end_{c}"] = pct(s)
            dirs = np.array([g.split("|")[1] for g in grp])
            for dname in ("charge", "discharge"):
                m = dirs == dname
                t_m = tested[:, m]
                rec[f"{dname}_tested_share"] = pct(t_m.mean(axis=1))
                rec[f"{dname}_exceed_pct"] = pct(100 * exc[:, m].mean(axis=1))
                rec[f"{dname}_exceed_on_tested_pct"] = pct(100 * (exc[:, m] & t_m).sum(axis=1) / np.maximum(t_m.sum(axis=1), 1))
            rows.append(rec)
            flat = {"kappa": kappa, "L": L, "rule": rule}
            for key, v in rec.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        flat[f"{key}_{kk}"] = round(vv, 4)
            traj.append(flat)
            print(f"kappa={kappa} L={L:2d} {rule:6s} tested={rec['tested_share']['mean']:.2f} "
                  f"exc={rec['request_exceed_pct']['mean']:6.2f}% exc|tested={rec['exceed_on_tested_pct']['mean']:6.2f}% "
                  f"clamp={rec['clamp_pct']['mean']:5.2f}% util={rec['median_util_pct']['mean']:6.2f}% "
                  f"groups={rec['joint_groups']['mean']:5.2f} s_end A1/A17/B="
                  f"{rec['s_end_A1']['mean']:.2f}/{rec['s_end_A17']['mean']:.2f}/{rec['s_end_B']['mean']:.2f} | "
                  f"chg tested={rec['charge_tested_share']['mean']:.2f} exc={rec['charge_exceed_pct']['mean']:5.2f}% "
                  f"exc|t={rec['charge_exceed_on_tested_pct']['mean']:5.2f}% ; dis tested={rec['discharge_tested_share']['mean']:.2f} "
                  f"exc={rec['discharge_exceed_pct']['mean']:5.2f}% exc|t={rec['discharge_exceed_on_tested_pct']['mean']:5.2f}%", flush=True)

pd.DataFrame(traj).to_csv(OUT / "summary.csv", index=False)
(OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

# sanity: FULL with L = 1 must reproduce the benchmark (28 exceedances, 11 groups) for every seed
chk = next(r for r in rows if r["rule"] == "FULL" and r["L"] == 1 and r["kappa"] == 1.0)
print("check FULL L=1: exceed % =", chk["request_exceed_pct"], "groups =", chk["joint_groups"])
