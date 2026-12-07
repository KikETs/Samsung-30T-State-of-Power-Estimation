"""Dump the final (Ls, V287 fixes) calibration predictions and fold centres without touching the experiment tree.
Imports the modules of experiments/unseen_cell_sop_20260914 read-only."""
import os, sys, json
from pathlib import Path
EXP = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP)); os.chdir(EXP)
import numpy as np, pandas as pd
import specaudit_v287 as SA
SA.CV.TMP = OUT / "tmp"                      # redirect any temp writes away from the experiment tree
S, V5, I6, A4 = SA.S, SA.V5, SA.I6, SA.A4
Bm = V5.load(); src = I6.sources(); J = SA.bench_J(Bm)
X = SA.build("Ls", src, Bm, R12=True, L1=True, S1=True, S2=True)
b0, ad, sc, Jc = SA.requests_all(X, J, SA.TAU)
# reproduction check against the manuscript numbers
r_ad = ad / J.truth.to_numpy(); r_b0 = b0 / J.truth.to_numpy()
print("scales", {c: v["scale"] for c, v in sc.items()})
print("AD exceed", int((r_ad > 1 + 1e-9).sum()), "B0 exceed", int((r_b0 > 1 + 1e-9).sum()))
# fold centres for every row (own fold out of sample, training cells in sample)
X["C"][["fold", "row_id", "m"]].to_csv(OUT / "fold_centres_Ls.csv", index=False)
X["Sc"][["train_cell", "row_id", "m"]].to_csv(OUT / "single_cell_centres_Ls.csv", index=False)
# the exact calibration sets used for each evaluated cell
fn = S.look(X["Bc"]); cal = S.cal_free_single(S.dis_from(X["sm"]), lambda c, d, rr: fn[(c, rr)])
rows = []
import inspect
for c in SA.CELLS:
    p, t, dropped = cal(X["Bc"], c)
    rows.append(pd.DataFrame({"eval_cell": c, "p": np.asarray(p, float), "y": np.asarray(t, float)}))
    print(c, "calibration rows", len(p), "dropped", dropped, "scale", V5.choose(p, t, SA.TAU))
pd.concat(rows).to_csv(OUT / "calibration_sets_Ls.csv", index=False)
pd.DataFrame({"row_id": J.row_id, "central": Jc.central, "truth": J.truth, "req_B0": b0, "req_AD": ad}).to_csv(OUT / "requests_Ls.csv", index=False)
print(inspect.getsource(S.cal_free_single))
print(inspect.getsource(S.dis_from))
