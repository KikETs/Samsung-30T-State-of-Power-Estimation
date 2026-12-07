"""Calibration-protocol mismatch check (analysis I).

Hypothesis: the fixed scale of the local predictors is conservative for A1/A17 and aggressive for B because the
starting scale is calibrated on single-cell discharge predictions, while the evaluated requests come from two-cell
fold models.

Inputs (read only):
  figures/20261105_r3/Fig4_plot_data.csv           final fold-model centres on the 672 evaluated queries
  .paper_state/.../leakfree_v272/strict_vpre_main.csv single-cell predictions of the five local predictors (V272,
                                                    before the V287 specification fixes) on the rows of the other cells
Limitations: the V287 fixes are not in the single-cell file, and the in-sample charge calibration predictions of the
fold models are not stored, so the starting scales cannot be reproduced exactly here.

usage: python run_calibration_mismatch.py <project root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "outputs/analysis_20261203"
CELLS = ("A1", "A17", "B")
S0 = {"A1": 0.76, "A17": 0.82, "B": 0.90}
GRID = np.round(np.arange(0.20, 1.5001, 0.01), 2)
TAU = 0.05

F4 = pd.read_csv(ROOT / "figures/20261105_r3/Fig4_plot_data.csv")
SV = pd.read_csv(ROOT / ".paper_state/audits/20261011_r5_reassessment/remote_sources/experiments/"
                 "unseen_cell_sop_20260914/leakfree_v272/strict_vpre_main.csv")


def logmed(W):
    with np.errstate(all="ignore"):
        L = np.log(W.to_numpy(float)); L[~np.isfinite(L)] = np.nan
        return np.exp(np.nanmedian(L, axis=1))


V287 = OUT / "server_v287"
if (V287 / "single_cell_centres_Ls.csv").exists():      # final predictor (Ls, V287 fixes), regenerated on the server
    W = pd.read_csv(V287 / "single_cell_centres_Ls.csv"); W["single"] = np.exp(W.m)
    SOURCE = "Ls (V287), server rerun"
else:                                                  # fallback: V272 single-cell file stored locally
    W = SV.pivot_table(index=["train_cell", "row_id"], columns="name", values="pred_power_W").reset_index()
    names = [c for c in W.columns if c not in ("train_cell", "row_id")]
    W["single"] = logmed(W[names]); SOURCE = "V272 (before V287 fixes)"
print("single-cell source:", SOURCE)
W = W[["train_cell", "row_id", "single"]].merge(F4[["row_id", "cell", "direction", "horizon_s", "truth", "central"]],
                                                  on="row_id", how="inner")


def choose(p, y, tau):
    """largest s in GRID with mean(s p > y + 1e-9) <= tau; 0.20 if none (Section 2.5 rule)"""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & (p > 0)
    p, y = p[ok], y[ok]
    best = 0.20
    for s in GRID:
        if np.mean(s * p > y + 1e-9) <= tau:
            best = s
    return float(best), int(len(p))


def err_stats(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & (p > 0)
    r = y[ok] / p[ok]
    return dict(n=int(ok.sum()), abs_med_pct=float(100 * np.median(np.abs(p[ok] / y[ok] - 1))),
                bias_med=float(np.median(p[ok] / y[ok])), q05_y_over_p=float(np.quantile(r, 0.05)),
                s_tau5=choose(p[ok], y[ok], TAU)[0])


rows = []
# 1) same queries, two predictors: fold model (two cells, out of sample) vs single-cell model e
for c in CELLS:
    Fc = F4[F4.cell == c]
    for d in ("discharge", "charge"):
        Fd = Fc[Fc.direction == d]
        if not len(Fd):
            continue
        rows.append(dict(rows_of=c, direction=d, model=f"fold {c} (two cells)", **err_stats(Fd.central, Fd.truth)))
        for e in CELLS:
            if e == c:
                continue
            We = W[(W.cell == c) & (W.direction == d) & (W.train_cell == e)]
            if len(We):
                rows.append(dict(rows_of=c, direction=d, model=f"{e} only", **err_stats(We.single, We.truth)))
T1 = pd.DataFrame(rows)
T1.to_csv(OUT / "I_same_rows_model_quality.csv", index=False)

# 2) per evaluated cell: discharge calibration set as in Section 2.5 versus the evaluated queries
rows2 = []
for c in CELLS:
    c1, c2 = [x for x in CELLS if x != c]
    cal = pd.concat([W[(W.cell == c1) & (W.train_cell == c2) & (W.direction == "discharge")],
                     W[(W.cell == c2) & (W.train_cell == c1) & (W.direction == "discharge")]])
    s_dis, n_dis = choose(cal.single, cal.truth, TAU)
    parts = {f"{a} by {b} only": err_stats(cal[cal.cell == a].single, cal[cal.cell == a].truth)
             for a, b in ((c1, c2), (c2, c1))}
    Fc = F4[F4.cell == c]
    s_eval, _ = choose(Fc.central, Fc.truth, TAU)
    s_eval_dis, _ = choose(Fc[Fc.direction == "discharge"].central, Fc[Fc.direction == "discharge"].truth, TAU)
    ex_fixed = float(np.mean(S0[c] * Fc.central.to_numpy() / Fc.truth.to_numpy() > 1 + 1e-9))
    rows2.append(dict(eval_cell=c, s0_manuscript=S0[c], s_discharge_cal_only=s_dis, n_discharge_cal=n_dis,
                      s_eval_oracle=s_eval, s_eval_oracle_discharge=s_eval_dis, fixed_exceed_pct=100 * ex_fixed,
                      **{f"{k}: abs_med_pct": v["abs_med_pct"] for k, v in parts.items()},
                      **{f"{k}: s_tau5": v["s_tau5"] for k, v in parts.items()}))
T2 = pd.DataFrame(rows2)
T2.to_csv(OUT / "I_calibration_vs_evaluation.csv", index=False)

# 3) cross-check of the single-cell file against the paper's single-cell column logic: rows per train cell
counts = W.groupby(["train_cell", "cell", "direction"]).size().rename("rows").reset_index()
counts.to_csv(OUT / "I_single_cell_coverage.csv", index=False)

# 4) counterfactual fixed scales on the evaluated queries, scored as in the manuscript
A = F4.sort_values(["cell", "order"]).reset_index(drop=True)
A["group"] = A.cell + "|" + A.direction + "|" + A.temp_C.astype(str) + "|" + A.horizon_s.astype(float).map(lambda x: f"{x:g}")
cen = np.nan_to_num(A.central.to_numpy(float), nan=0.0)
y = A.truth.to_numpy(float)


def scored(req, label):
    r = req / y; exc = r > 1 + 1e-9; u = np.minimum(r, 1.0)
    g = pd.DataFrame({"group": A.group, "exc": exc, "u": u}).groupby("group").agg(n=("exc", "size"), k=("exc", "sum"), med=("u", "median"))
    joint = (g.med >= 0.80 - 1e-12) & (g.k / g.n <= 0.10 + 1e-12); strict = (g.med >= 0.80 - 1e-12) & (g.k == 0)
    per_cell = {c: round(100 * exc[A.cell.to_numpy() == c].mean(), 2) for c in CELLS}
    return dict(config=label, exceed=int(exc.sum()), exceed_pct=round(100 * exc.mean(), 2),
                median_util_pct=round(100 * np.median(u), 2), joint=int(joint.sum()), strict=int(strict.sum()),
                **{f"exceed_pct_{c}": v for c, v in per_cell.items()})


def adapt_from(start):
    st, out = {}, []
    for c, p, t in zip(A.cell, cen, y):
        if c not in st:
            st[c] = np.log(start[c])
        q = np.exp(st[c]) * p if p > 0 else 0.0
        e = 1.0 if q / t > 1 + 1e-9 else 0.0
        st[c] = float(np.clip(st[c] + 0.05 * (TAU - e), np.log(0.20), np.log(1.50))); out.append(q)
    return np.array(out)


sc = A.cell.map
oracle = dict(zip(T2.eval_cell, T2.s_eval_oracle))
noB = {"A1": float(T2.loc[T2.eval_cell == "A1", "B by A17 only: s_tau5"].iloc[0]),
       "A17": float(T2.loc[T2.eval_cell == "A17", "B by A1 only: s_tau5"].iloc[0]), "B": S0["B"]}
rows4 = [scored(sc(S0).to_numpy() * cen, "fixed, manuscript starting scales"),
         scored(A.request.to_numpy(float), "adaptive, manuscript (Fig. 4 requests)"),
         scored(adapt_from(S0), "adaptive, rerun from manuscript starting scales"),
         scored(sc(oracle).to_numpy() * cen, "fixed, hindsight per-cell scale (uses evaluated outcomes)"),
         scored(adapt_from(oracle), "adaptive, started from the hindsight scale"),
         scored(sc(noB).to_numpy() * cen, "fixed, A1/A17 folds without B-only predictions (post hoc)")]
T4 = pd.DataFrame(rows4)
T4.insert(1, "scales", [str(S0), "-", str(S0), str(oracle), str(oracle), str(noB)])
T4.to_csv(OUT / "I_counterfactual_fixed_scales.csv", index=False)

# 5) reproduction checks against the server rerun (only when the V287 files exist)
if (V287 / "calibration_sets_Ls.csv").exists():
    CS = pd.read_csv(V287 / "calibration_sets_Ls.csv"); FC = pd.read_csv(V287 / "fold_centres_Ls.csv")
    chk = {c: choose(CS[CS.eval_cell == c].p, CS[CS.eval_cell == c].y, TAU)[0] for c in CELLS}
    own = FC[FC.fold == FC.row_id.map(F4.set_index("row_id").cell)]
    d = own.merge(F4[["row_id", "central"]], on="row_id")
    rel = np.nanmax(np.abs(np.exp(d.m) / d.central - 1))
    print("check s0 from server calibration sets:", chk, "manuscript", S0)
    print("check own-fold centres vs Fig4 central: max rel diff", rel, "rows", len(d))
    # share of the calibration set coming from B-only predictions, and the charge in-sample part
    rows5 = []
    for c in CELLS:
        c1, c2 = [x for x in CELLS if x != c]
        dis = pd.concat([W[(W.cell == c1) & (W.train_cell == c2) & (W.direction == "discharge")],
                         W[(W.cell == c2) & (W.train_cell == c1) & (W.direction == "discharge")]])
        chg_ids = F4[(F4.cell.isin([c1, c2])) & (F4.direction == "charge")].row_id
        chg = FC[(FC.fold == c) & FC.row_id.isin(chg_ids)].merge(F4[["row_id", "truth"]], on="row_id")
        rows5.append(dict(eval_cell=c, n_dis=len(dis), n_dis_by_B_only=int((dis.train_cell == "B").sum()),
                          s_dis=choose(dis.single, dis.truth, TAU)[0], n_chg_insample=len(chg),
                          s_chg_insample=choose(np.exp(chg.m), chg.truth, TAU)[0] if len(chg) else np.nan,
                          s_pooled=chk[c]))
    T5 = pd.DataFrame(rows5); T5.to_csv(OUT / "I_calibration_decomposition.csv", index=False)
    print(T5.to_string(index=False)); print()

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(T4.drop(columns="scales").to_string(index=False)); print()
print(T1.round(3).to_string(index=False)); print()
print(T2.round(3).T.to_string()); print()
print(counts.to_string(index=False))
json.dump(dict(same_rows=T1.to_dict("records"), calibration=T2.to_dict("records")),
          open(OUT / "I_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
