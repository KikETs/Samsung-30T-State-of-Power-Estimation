"""M4. Metrics and statistics for the main comparison (adapted vs fixed scale at tau = 5 %).

1. Primary continuous metrics with uncertainty:
   - overall and per-cell exceedance rate, Clopper-Pearson 95 % interval (queries treated as independent)
   - the same with a cluster bootstrap over sweeps (files) within each cell, 10,000 resamples (queries of a sweep kept together)
   - median utilisation and the paired difference adapted - fixed, cluster bootstrap
2. Group-count sensitivity: passing counts over the threshold grid for both policies and their difference,
   the share of queries in passing groups, and the counts restricted to groups with at least 10 queries.
The requests are the realised requests of each policy; the bootstrap resamples outcomes, not the adaptation.
Usage: python run_metrics.py <project root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TOL = 1e-9
B = 10000
rng = np.random.default_rng(20261204)

q = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv").sort_values(["cell", "order"]).reset_index(drop=True)
q["group"] = q["cell"] + "|" + q["direction"] + "|" + q["temp_C"].astype(str) + "|" + q["horizon_s"].astype(float).map(lambda x: f"{x:g}")
s0 = q.groupby("cell")["scale"].first()
q["req_ad"] = q["request"]
q["req_fx"] = np.where(np.isfinite(q.central) & (q.central > 0), q.cell.map(s0) * q.central, 0.0)
for p in ("ad", "fx"):
    r = q[f"req_{p}"] / q.truth
    q[f"exc_{p}"] = (r > 1 + TOL).astype(float)
    q[f"u_{p}"] = np.minimum(r, 1.0)
assert int(q.exc_ad.sum()) == 28 and int(q.exc_fx.sum()) == 7
print("sweeps per cell:", q.groupby("cell")["file"].nunique().to_dict(), "| queries per sweep (median):", q.groupby("file").size().median())


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


# ---------------------------------------------------------------- 1. continuous metrics
clusters = {c: [g.index.to_numpy() for _, g in cq.groupby("file")] for c, cq in q.groupby("cell")}


def boot_idx():
    idx = []
    for c, cl in clusters.items():
        pick = rng.integers(0, len(cl), len(cl))
        idx.extend(np.concatenate([cl[i] for i in pick]))
    return np.array(idx)


stats = {"exc_ad": [], "exc_fx": [], "u_ad": [], "u_fx": [], "du": [], "dexc": []}
cell_stats = {c: {"exc_ad": [], "exc_fx": []} for c in clusters}
for _ in range(B):
    i = boot_idx(); d = q.loc[i]
    stats["exc_ad"].append(d.exc_ad.mean()); stats["exc_fx"].append(d.exc_fx.mean())
    stats["u_ad"].append(d.u_ad.median()); stats["u_fx"].append(d.u_fx.median())
    stats["du"].append((d.u_ad - d.u_fx).median()); stats["dexc"].append(d.exc_ad.mean() - d.exc_fx.mean())
    for c in clusters:
        dc = d[d.cell == c]
        cell_stats[c]["exc_ad"].append(dc.exc_ad.mean()); cell_stats[c]["exc_fx"].append(dc.exc_fx.mean())

pc = lambda a: [round(100 * float(np.percentile(a, 2.5)), 2), round(100 * float(np.percentile(a, 97.5)), 2)]
cont = []
for p, name in (("ad", "adapted"), ("fx", "fixed")):
    k, n = int(q[f"exc_{p}"].sum()), len(q)
    cont.append(dict(policy=name, scope="all", n=n, exceed=k, exceed_pct=round(100 * k / n, 2),
                     cp95=[round(100 * x, 2) for x in cp(k, n)], cluster_boot95=pc(stats[f"exc_{p}"]),
                     median_util_pct=round(100 * q[f"u_{p}"].median(), 2), util_cluster_boot95=pc(stats[f"u_{p}"])))
    for c, cq in q.groupby("cell"):
        k, n = int(cq[f"exc_{p}"].sum()), len(cq)
        cont.append(dict(policy=name, scope=c, n=n, exceed=k, exceed_pct=round(100 * k / n, 2),
                         cp95=[round(100 * x, 2) for x in cp(k, n)], cluster_boot95=pc(cell_stats[c][f"exc_{p}"]),
                         median_util_pct=round(100 * cq[f"u_{p}"].median(), 2)))
diff = dict(median_paired_util_diff_pp=round(100 * (q.u_ad - q.u_fx).median(), 2), util_diff_cluster_boot95=pc(stats["du"]),
            exceed_diff_pp=round(100 * (q.exc_ad.mean() - q.exc_fx.mean()), 2), exceed_diff_cluster_boot95=pc(stats["dexc"]),
            share_queries_util_higher_adapted=round(float(np.mean(q.u_ad > q.u_fx + 1e-12)), 3))
C = pd.DataFrame(cont)
C.to_csv(OUT / "continuous_metrics.csv", index=False)
print(C.to_string(index=False)); print(diff)

# ---------------------------------------------------------------- 2. group-count sensitivity
def groups(p, umin, xmax, min_n=0):
    g = q.groupby("group").agg(nq=(f"exc_{p}", "size"), nx=(f"exc_{p}", "sum"), mu=(f"u_{p}", "median"))
    g = g[g.nq >= min_n]
    ok = (g.mu >= umin - 1e-12) & (g.nx / g.nq <= xmax + 1e-12)
    return int(ok.sum()), float(g.nq[ok].sum() / len(q)), len(g)


grid = []
for umin in np.round(np.arange(0.70, 0.9001, 0.05), 2):
    for xmax in np.round(np.arange(0.05, 0.2001, 0.05), 2):
        for min_n in (0, 10):
            na, sa, ng = groups("ad", umin, xmax, min_n); nf, sf, _ = groups("fx", umin, xmax, min_n)
            grid.append(dict(util_min_pct=round(100 * umin), exceed_max_pct=round(100 * xmax), min_group_size=min_n, groups=ng,
                             adapted=na, fixed=nf, diff=na - nf, adapted_query_share=round(sa, 3), fixed_query_share=round(sf, 3)))
Gd = pd.DataFrame(grid)
Gd.to_csv(OUT / "threshold_grid.csv", index=False)
for min_n in (0, 10):
    g = Gd[Gd.min_group_size == min_n]
    print(f"\nmin group size {min_n}: adapted count range {g.adapted.min()}-{g.adapted.max()}, fixed {g.fixed.min()}-{g.fixed.max()}, "
          f"diff range {g['diff'].min()}..{g['diff'].max()}, adapted>fixed in {int((g['diff'] > 0).sum())}/{len(g)}, "
          f"equal {int((g['diff'] == 0).sum())}, below {int((g['diff'] < 0).sum())}")
    print(g.pivot(index="util_min_pct", columns="exceed_max_pct", values="diff").to_string())
    print("query share adapted - fixed:")
    print((g.pivot(index="util_min_pct", columns="exceed_max_pct", values="adapted_query_share")
           - g.pivot(index="util_min_pct", columns="exceed_max_pct", values="fixed_query_share")).round(3).to_string())

(OUT / "summary.json").write_text(json.dumps({"continuous": cont, "paired": diff}, indent=1, default=float), encoding="utf-8")
