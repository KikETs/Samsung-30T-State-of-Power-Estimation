"""Additional analyses for the pre-submission review of 2026-12-03.

Reads stored per-query results only (no raw data):
  figures/20261105_r3/Fig4_plot_data.csv     adapted trajectory at tau = 5 % (central, truth, scale, order)
  comparisons/20261104_ecm_rls/inputs/bench_rows.csv   row metadata (context_pulses, V0, soc_point)
  figures/20261104_r2/Fig5_plot_data.csv     81-target sweep (realised exceedance, median util, groups)
  .paper_state/.../chen_v266/rows_tau5_M.csv  Chen reproduction requests at tau = 5 %

Usage: python run_analyses.py <project root>
Writes CSV/JSON/PNG next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

GAMMA, TAU_STAR = 0.05, 0.05
LO, HI = np.log(0.20), np.log(1.50)
REL_TOL = 1e-9
V_LIM = {"charge": 4.15, "discharge": 2.55}
CHEN = ROOT / ".paper_state/audits/20261011_r5_reassessment/remote_sources/experiments/unseen_cell_sop_20260914/chen_v266/rows_tau5_M.csv"

checks = []


def check(name, got, want, tol=0.0):
    ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) else (got == want)
    checks.append({"check": name, "got": got, "want": want, "ok": bool(ok)})
    return ok


# ---------------------------------------------------------------- inputs
ad = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv")
bench = pd.read_csv(ROOT / "comparisons/20261104_ecm_rls/inputs/bench_rows.csv")
ad = ad.merge(bench[["row_id", "context_pulses", "V0", "soc_point"]], on="row_id", how="left", validate="1:1")
ad = ad.sort_values(["cell", "order"]).reset_index(drop=True)
ad["group"] = (ad["cell"] + "|" + ad["direction"] + "|" + ad["temp_C"].astype(str) + "|" + ad["horizon_s"].astype(float).map(lambda x: f"{x:g}"))
S0 = ad.groupby("cell")["scale"].first().to_dict()
ad["s0"] = ad["cell"].map(S0)


def score(df, req_col="req", y_col="truth", exc_col=None):
    r = df[req_col] / df[y_col]
    exc = (r > 1 + REL_TOL) if exc_col is None else df[exc_col]
    return exc.astype(bool), np.minimum(r, 1.0)


def groups_pass(df, exc, util):
    g = pd.DataFrame({"group": df["group"], "exc": exc, "util": util})
    agg = g.groupby("group").agg(n=("exc", "size"), n_exc=("exc", "sum"), med=("util", "median"))
    joint = (agg["med"] >= 0.80 - 1e-12) & (agg["n_exc"] / agg["n"] <= 0.10 + 1e-12)
    strict = (agg["med"] >= 0.80 - 1e-12) & (agg["n_exc"] == 0)
    return agg.assign(joint=joint, strict=strict)


def summary(df, exc, util, label):
    agg = groups_pass(df, exc, util)
    return {"config": label, "n": int(len(df)), "exceed": int(exc.sum()),
            "exceed_pct": round(100 * exc.mean(), 2), "median_util_pct": round(100 * util.median(), 2),
            "joint": int(agg["joint"].sum()), "strict": int(agg["strict"].sum())}


def adapt(df, key_cols, start, exc_fn=None):
    """Re-run Eq. (1) in processing order; one log-scale state per key."""
    state, scales, reqs = {}, [], []
    for row in df.itertuples(index=False):
        key = tuple(getattr(row, c) for c in key_cols)
        if key not in state:
            state[key] = np.log(start(row))
        s = np.exp(state[key])
        p = s * row.central if np.isfinite(row.central) and row.central > 0 else 0.0
        if exc_fn is None:
            e = 1.0 if p / row.truth > 1 + REL_TOL else 0.0
        else:
            e = exc_fn(row, p)
        state[key] = float(np.clip(state[key] + GAMMA * (TAU_STAR - e), LO, HI))
        scales.append(s)
        reqs.append(p)
    return np.array(scales), np.array(reqs)


results = {}

# ---------------------------------------------------------------- A. reproduce main numbers
sc, rq = adapt(ad, ["cell"], lambda r: S0[r.cell])
check("A: replayed scale equals stored scale (max abs diff)", float(np.max(np.abs(sc - ad["scale"]))), 0.0, 1e-6)
ad["req_on"] = rq
ad["req_fx"] = np.where(np.isfinite(ad["central"]), ad["s0"] * ad["central"], 0.0)
exc_on, u_on = score(ad, "req_on")
exc_fx, u_fx = score(ad, "req_fx")
main_on = summary(ad, exc_on, u_on, "online, shared scale per cell (main)")
main_fx = summary(ad, exc_fx, u_fx, "fixed scale")
for k, v in {"exceed": 28, "joint": 11, "strict": 4}.items():
    check(f"A: online {k}", main_on[k], v)
check("A: online median util", main_on["median_util_pct"], 89.09, 0.005)
for k, v in {"exceed": 7, "joint": 8, "strict": 6}.items():
    check(f"A: fixed {k}", main_fx[k], v)
check("A: fixed median util", main_fx["median_util_pct"], 78.89, 0.005)
results["A_main"] = [main_fx, main_on]

# ---------------------------------------------------------------- B. calibration curve (target vs realised)
f5 = pd.read_csv(ROOT / "figures/20261104_r2/Fig5_plot_data.csv")
f5["tau_pct"] = 100 * f5["tau"]
f5["real_pct"] = 100 * f5["int_rate"]
cal_rows = []
for (m, s), d in f5.groupby(["method", "scale"]):
    d = d.sort_values("tau")
    dev = d["real_pct"] - d["tau_pct"]
    win = d[(d["tau_pct"] >= 2) & (d["tau_pct"] <= 10)]
    cal_rows.append({"method": m, "scale": s, "points": len(d),
                     "mean_abs_dev_pp_all": round(dev.abs().mean(), 2),
                     "mean_dev_pp_all": round(dev.mean(), 2),
                     "mean_abs_dev_pp_2to10": round((win["real_pct"] - win["tau_pct"]).abs().mean(), 2),
                     "realised_at_tau5": round(float(d.loc[np.isclose(d["tau"], 0.05), "real_pct"].iloc[0]), 2)
                     if np.isclose(d["tau"], 0.05).any() else None})
cal = pd.DataFrame(cal_rows)
cal.to_csv(OUT / "B_calibration_summary.csv", index=False)
results["B_calibration"] = cal.to_dict("records")

# ---------------------------------------------------------------- C. matched-risk utilisation differences
lp = f5[f5["method"] == "Five local predictors"]
fx = lp[lp["scale"] == "Fixed"].sort_values("tau")
on = lp[lp["scale"] == "Online"].sort_values("tau")
rows = []
for r in on.itertuples():
    cand = fx[fx["int_rate"] <= r.int_rate + 1e-12]
    if cand.empty:
        rows.append({"tau": r.tau, "online_rate": r.int_rate, "d_util_pp": np.nan, "d_groups": np.nan})
        continue
    rows.append({"tau": r.tau, "online_rate": r.int_rate,
                 "online_util": r.util_q50, "frontier_util": cand["util_q50"].max(),
                 "d_util_pp": 100 * (r.util_q50 - cand["util_q50"].max()),
                 "online_groups": r.closed_loop, "frontier_groups": cand["closed_loop"].max(),
                 "d_groups": r.closed_loop - cand["closed_loop"].max()})
cd = pd.DataFrame(rows)
cd.to_csv(OUT / "C_matched_risk_differences.csv", index=False)
v = cd["d_util_pp"].dropna()
g = cd["d_groups"].dropna()
win = cd[(cd["tau"] >= 0.02) & (cd["tau"] <= 0.10)]
results["C_matched_risk"] = {
    "points_with_frontier": int(v.size),
    "util_higher": int((v > 0).sum()),
    "util_diff_pp_min": round(v.min(), 2), "util_diff_pp_q25": round(v.quantile(.25), 2),
    "util_diff_pp_median": round(v.median(), 2), "util_diff_pp_q75": round(v.quantile(.75), 2),
    "util_diff_pp_max": round(v.max(), 2),
    "util_diff_pp_median_tau2to10": round(win["d_util_pp"].median(), 2),
    "groups_higher": int((g > 0).sum()), "groups_equal": int((g == 0).sum()), "groups_lower": int((g < 0).sum()),
    "groups_tau2to10_higher_equal_lower": [int((win["d_groups"] > 0).sum()), int((win["d_groups"] == 0).sum()),
                                          int((win["d_groups"] < 0).sum())],
}
check("C: util higher at 77 points", results["C_matched_risk"]["util_higher"], 77)
check("C: groups higher/equal/lower 12/17/52",
      (results["C_matched_risk"]["groups_higher"], results["C_matched_risk"]["groups_equal"],
       results["C_matched_risk"]["groups_lower"]), (12, 17, 52))

# ---------------------------------------------------------------- D. first-query split
feats = pd.read_csv(ROOT / "comparisons/20261014_baseline_pilot/sources/specaudit_v287/feats_fixed.csv",
                    usecols=["row_id", "prev_P", "last_sign", "V_end", "V_pre"])
ad = ad.merge(feats, on="row_id", how="left", validate="1:1")
ad["first"] = ad["prev_P"].isna()
ad["first_fc"] = ad["first"] & (ad["last_sign"] == "chg") & (ad["V_end"] >= 4.19)
check("D: first queries", int(ad["first"].sum()), 49)
check("D: first charge queries", int((ad["first"] & (ad["direction"] == "charge")).sum()), 47)
check("D: first queries after a full charge", int(ad["first_fc"].sum()), 7)
drows = []
for name, mask in [("first queries", ad["first"]), ("  after a full charge", ad["first_fc"]),
                   ("  other first queries", ad["first"] & ~ad["first_fc"]), ("other queries", ~ad["first"])]:
    for cfg, exc, u in [("fixed", exc_fx, u_fx), ("online", exc_on, u_on)]:
        drows.append({"subset": name, "config": cfg, "n": int(mask.sum()),
                      "charge": int((mask & (ad["direction"] == "charge")).sum()),
                      "exceed": int(exc[mask].sum()), "exceed_pct": round(100 * exc[mask].mean(), 2),
                      "median_util_pct": round(100 * u[mask].median(), 2)})
dd = pd.DataFrame(drows)
dd.to_csv(OUT / "D_first_query_split.csv", index=False)
results["D_first_query"] = dd.to_dict("records")
check("D: online first-query exceedances", int(exc_on[ad["first"]].sum()), 6)

# ---------------------------------------------------------------- E. query-weighted / per-cell / small groups
erows = []
for cfg, exc, u in [("fixed", exc_fx, u_fx), ("online", exc_on, u_on)]:
    for cell, d in ad.groupby("cell"):
        idx = d.index
        erows.append({"level": "cell", "unit": cell, "config": cfg, "n": len(d),
                      "exceed_pct": round(100 * exc[idx].mean(), 2), "median_util_pct": round(100 * u[idx].median(), 2)})
    for dirn, d in ad.groupby("direction"):
        idx = d.index
        erows.append({"level": "direction", "unit": dirn, "config": cfg, "n": len(d),
                      "exceed_pct": round(100 * exc[idx].mean(), 2), "median_util_pct": round(100 * u[idx].median(), 2)})
    agg = groups_pass(ad, exc, u)
    big = agg[agg["n"] >= 10]
    w_joint = (agg["joint"] * agg["n"]).sum() / agg["n"].sum()
    erows.append({"level": "groups n>=10", "unit": f"{len(big)} groups", "config": cfg, "n": int(big["n"].sum()),
                  "joint": int(big["joint"].sum()), "strict": int(big["strict"].sum())})
    erows.append({"level": "query-weighted pass share", "unit": "all", "config": cfg, "n": len(ad),
                  "joint_query_share_pct": round(100 * w_joint, 2),
                  "strict_query_share_pct": round(100 * (agg["strict"] * agg["n"]).sum() / agg["n"].sum(), 2)})
ed = pd.DataFrame(erows)
ed.to_csv(OUT / "E_weighted_and_cell_metrics.csv", index=False)
results["E_weighted"] = ed.to_dict("records")

# ---------------------------------------------------------------- F. tolerance-aware exceedance
ad["headroom_raw"] = np.where(ad["direction"] == "charge", V_LIM["charge"] - ad["V0"], ad["V0"] - V_LIM["discharge"])
ad["tol_ratio"] = 0.040 / ad["headroom_raw"]
check("F: queries with 40 mV > 20 % of headroom", int((ad["tol_ratio"] > 0.20).sum()), 164)
frows = []
for label, thr in [("strict (1e-9)", pd.Series(REL_TOL, index=ad.index)),
                   ("excess > 1 %", pd.Series(0.01, index=ad.index)),
                   ("excess > 5 %", pd.Series(0.05, index=ad.index)),
                   ("excess > 40 mV / headroom", ad["tol_ratio"])]:
    for cfg, col in [("fixed", "req_fx"), ("online", "req_on")]:
        r = ad[col] / ad["truth"]
        exc = r > 1 + thr
        util = np.minimum(r, 1.0)
        s = summary(ad, exc, util, f"{cfg}, rescored, {label}")
        frows.append({"definition": label, "adaptation_signal": "unchanged (1e-9)", **s})
    # adaptation re-run with the tolerance-aware signal
    _, rq2 = adapt(ad.assign(thr=thr.values), ["cell"], lambda r: S0[r.cell],
                   exc_fn=lambda row, p: 1.0 if p / row.truth > 1 + row.thr else 0.0)
    r = rq2 / ad["truth"]
    exc = r > 1 + thr
    s = summary(ad, exc, np.minimum(r, 1.0), f"online, re-adapted, {label}")
    frows.append({"definition": label, "adaptation_signal": "same definition", **s})
fd = pd.DataFrame(frows)
fd.to_csv(OUT / "F_tolerance_aware_exceedance.csv", index=False)
results["F_tolerance"] = fd.to_dict("records")

# ---------------------------------------------------------------- G. scale sharing ablation
grows = [main_on]
for label, keys in [("online, one scale per cell and direction", ["cell", "direction"]),
                    ("online, one scale per cell, direction and temperature", ["cell", "direction", "temp_C"]),
                    ("online, one scale per group", ["group"])]:
    _, rq3 = adapt(ad, keys, lambda r: S0[r.cell])
    tmp = ad.assign(req=rq3)
    exc, u = score(tmp, "req")
    s = summary(tmp, exc, u, label)
    agg = groups_pass(tmp, exc, u)
    s["B_minus20_med"] = round(100 * agg.loc["B|discharge|-20|10", "med"], 1)
    s["B_minus10_med"] = round(100 * agg.loc["B|discharge|-10|10", "med"], 1)
    s["failing_groups"] = "; ".join(agg.index[~agg["joint"]])
    grows.append(s)
agg0 = groups_pass(ad, exc_on, u_on)
grows[0] = {**main_on, "B_minus20_med": round(100 * agg0.loc["B|discharge|-20|10", "med"], 1),
            "B_minus10_med": round(100 * agg0.loc["B|discharge|-10|10", "med"], 1),
            "failing_groups": "; ".join(agg0.index[~agg0["joint"]])}
gd = pd.DataFrame(grows)
gd.to_csv(OUT / "G_scale_sharing_ablation.csv", index=False)
results["G_scale_sharing"] = gd.to_dict("records")

# ---------------------------------------------------------------- H. Chen reproduction with online adaptation
ch = pd.read_csv(CHEN)
ch = ch.merge(ad[["row_id", "cell", "order", "group", "truth"]].rename(columns={"truth": "truth_bench"}),
              on="row_id", how="inner", validate="1:1")
check("H: Chen rows", len(ch), 672)
check("H: Chen truth equals bench truth (max abs diff)", float((ch["truth"] - ch["truth_bench"]).abs().max()), 0.0, 1e-9)
ch["s_fixed"] = ch["pred"] / ch["central"]
chen_s0 = ch.groupby(["cell", "direction"])["s_fixed"].agg(["min", "max"]).round(4)
check("H: Chen fixed scale constant within cell/direction",
      float((chen_s0["max"] - chen_s0["min"]).max()), 0.0, 1e-6)
S0C = ch.groupby(["cell", "direction"])["s_fixed"].first().to_dict()
ch = ch.sort_values(["cell", "order"]).reset_index(drop=True)
ch["req"] = ch["pred"]
exc, u = score(ch, "req")
chen_fx = summary(ch, exc, u, "Chen, fixed scales (charge/discharge)")
check("H: Chen fixed exceedances", chen_fx["exceed"], 99)
check("H: Chen fixed median util", chen_fx["median_util_pct"], 56.49, 0.005)
hrows = [chen_fx]
for label, keys in [("Chen, online per cell and direction from fixed scales", ["cell", "direction"]),
                    ("Chen, online shared per cell from discharge scale 0.20", ["cell"])]:
    start = (lambda r: S0C[(r.cell, r.direction)]) if len(keys) == 2 else (lambda r: S0C[(r.cell, "discharge")])
    _, rq4 = adapt(ch, keys, start)
    tmp = ch.assign(req=rq4)
    exc, u = score(tmp, "req")
    hrows.append(summary(tmp, exc, u, label))
hd = pd.DataFrame(hrows)
hd.to_csv(OUT / "H_chen_with_adaptation.csv", index=False)
results["H_chen"] = hd.to_dict("records")
results["H_chen_fixed_scales"] = {f"{k[0]}|{k[1]}": round(v, 4) for k, v in S0C.items()}

# ---------------------------------------------------------------- figure: calibration curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
ax = axes[0]
for s, c, mk in [("Fixed", "#d6455f", "s"), ("Online", "#3a6ea5", "o")]:
    d = lp[lp["scale"] == s].sort_values("tau")
    ax.plot(d["tau_pct"], d["real_pct"], marker=mk, ms=3, lw=1, color=c, mfc="white" if s == "Fixed" else c, label=s)
ax.plot([0, 20], [0, 20], color="0.6", lw=0.8, ls="--", label="Realised = target")
ax.axvline(5, color="0.6", lw=0.6, ls=":")
ax.set_xlabel("Calibration target $\\tau$ (%)  [$\\tau^* = \\tau$]")
ax.set_ylabel("Realised exceedance rate (%)")
ax.set_xlim(0, 20); ax.set_ylim(0, 21)
ax.legend(frameon=False, fontsize=8)
ax.set_title("(a) Five local predictors", fontsize=9, loc="left")
ax = axes[1]
ax.plot(cd["tau"] * 100, cd["d_util_pp"], color="#3a6ea5", marker="o", ms=3, lw=1)
ax.axhline(0, color="0.6", lw=0.8)
ax.axvline(5, color="0.6", lw=0.6, ls=":")
ax.set_xlabel("Calibration target $\\tau$ (%)")
ax.set_ylabel("Online minus fixed frontier,\nmedian utilisation (pp)")
ax.set_xlim(0, 20)
ax.set_title("(b) Matched-risk utilisation difference", fontsize=9, loc="left")
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "B_calibration_curve.png", dpi=160)
fig.savefig(OUT / "B_calibration_curve.pdf")

# ---------------------------------------------------------------- write
pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
(OUT / "results.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                  encoding="utf-8")
bad = [c for c in checks if not c["ok"]]
print(f"checks: {len(checks) - len(bad)}/{len(checks)} ok")
for c in bad:
    print("FAIL", c)
