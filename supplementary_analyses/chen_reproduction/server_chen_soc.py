"""M5b. Chen et al. reproduction: does an OCV-consistent state of charge at the query remove the overestimate?

The reported reproduction feeds the LSTM a coulomb count on the rated 3.0 Ah from the last full charge. On the aged
benchmark cells (cell B: 2.600 Ah) this count lags the true state of charge, so at low state of charge the model
sees a higher state of charge than the cell has. Here the trained fold checkpoints of the reported reproduction
(chen_v266, no retraining) are re-run with the state of charge replaced at inference:
  M       reported arm: state carried from the sweep start, search from the coulomb count (check: equals the paper)
  M_ocv   same state, search started from the state of charge of the measured rest voltage before the query,
          read from the open-circuit-voltage table of a new cell of the same model (Kollmeyer HPPC, nearest temperature)
  W_ocv   200 s window ending at the query with the window's state of charge shifted so that its last value is the
          OCV state of charge, zero initial state, search from the OCV state of charge
  R2_*    the same arms for the model trained in the paper's own setting, on the 49 voltage-limited 10 s rows of cell B
Uses the modules of experiments/unseen_cell_sop_20260914 read-only; writes ./out."""
import os
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
OCVF = Path(__file__).resolve().parent / "samsung30t_ocv.csv"
sys.path.insert(0, str(EXP)); os.chdir(EXP)
import numpy as np
import pandas as pd
import torch
import chen_v265 as C

# The original stream cache was deleted; read the rebuilt one (rebuild_stream.py, all 672 row indices verified) instead
# of the module's own cache path, which resolves through symlinks to the original experiment folder.
CACHE = Path(__file__).resolve().parent / "cache"
_SS = C.SS


def _load_stream(cell):
    z = np.load(CACHE / f"rpcwby_stream_{cell}.npz"); ok = z["ok"]
    s = dict(t=z["t"][ok], V=z["V"][ok], I=z["I"][ok], T=z["T"][ok], seg=z["segment"][ok], raw_index=np.flatnonzero(ok), name=cell)
    dt = np.r_[1., np.diff(s["t"])]; dt[np.r_[True, s["seg"][1:] != s["seg"][:-1]]] = 1.; s["dt"] = dt.astype(np.float32)
    s["cs"] = _SS.D.full_charge_starts(s); return s


def _rows_of(cell, s):
    R = pd.read_csv(CACHE / "rpcwby_stream_rows.csv"); R = R[R.cell == C.CELLS[cell]].copy()
    B = C.V5.load()[["row_id", "evaluation_group", "direction", "temp_C", "horizon_s", "truth"]]
    R = R.drop(columns=["direction"]).merge(B, on="row_id", how="left"); assert R.truth.notna().all()
    pos = lambda v: np.searchsorted(s["raw_index"], v.to_numpy().astype(np.int64))
    R["bo"], R["h0"], R["qp"] = pos(R.blackout_index), pos(R.h0_index), pos(R.pulse_index); R["pre"] = R.qp - 1
    return R.reset_index(drop=True)


_SS.load_stream = _load_stream
C.rows_of = _rows_of

LV = C.LV
OCV = pd.read_csv(OCVF)


def soc_from_v(T, v):
    t = min(OCV.T_nominal_C.unique(), key=lambda x: abs(x - T))
    q = OCV[OCV.T_nominal_C == t].sort_values("ocv_V")
    return float(np.interp(v, q.ocv_V.to_numpy(), q.soc.to_numpy()))


@torch.no_grad()
def infer(cell, ckpt, rows=None, dev="cuda"):
    """chen_v265.infer_cell with the extra OCV arms (same states, same search)."""
    m, sx, sy = C.load_model(ckpt, dev); s = C.stream(cell); R = C.rows_of(cell, s)
    if rows is not None:
        R = R[R.row_id.isin(rows)].reset_index(drop=True)
    seg = s["seg"]; seg_start = lambda p: int(np.searchsorted(seg, seg[p], side="left"))
    R["start"] = [h if seg[h] == seg[p] else seg_start(p) for h, p in zip(R.h0, R.pre)]
    n = len(R); H = torch.zeros(2, n, 256, device=dev); Cc = torch.zeros(2, n, 256, device=dev)
    WH, WC = torch.zeros(2, n, 256, device=dev), torch.zeros(2, n, 256, device=dev)
    soc_q, T_q, v_meas, Lr = (np.full(n, np.nan) for _ in range(4)); soc_ocv = np.full(n, np.nan)
    for st0, g in R.groupby("start"):
        last = int(g.pre.max()); G = C.grid(s, st0, last, "soc_inf"); X = np.stack([G["SOC"], G["T"], G["P"]], 1)
        state = None; done = 0
        for i in g.sort_values("pre").index:
            k = int(np.floor(s["t"][R.at[i, "pre"]] - s["t"][st0]))
            if k + 1 > done:
                _, state = C.step(m, sx, sy, X[done:k + 1][None], state, dev); done = k + 1
            H[:, i], Cc[:, i] = state[0][:, 0], state[1][:, 0]
            soc_q[i], T_q[i], v_meas[i] = G["SOC"][k], G["T"][k], G["V"][k]; Lr[i] = R.at[i, "horizon_s"]
            soc_ocv[i] = soc_from_v(T_q[i], v_meas[i])
            a = max(0, k + 1 - (LV.WINDOW - int(round(Lr[i])))); Xw = X[a:k + 1].copy(); Xw[:, 0] += soc_ocv[i] - soc_q[i]
            _, wst = C.step(m, sx, sy, Xw[None], None, dev); WH[:, i], WC[:, i] = wst[0][:, 0], wst[1][:, 0]
    L = np.round(Lr).astype(int); d = R.direction.to_numpy(); zero = np.zeros(n)
    out = R[["row_id", "evaluation_group", "direction", "temp_C", "horizon_s", "truth"]].copy()
    out["soc_q"], out["soc_ocv"], out["T_q"], out["v_meas"] = soc_q, soc_ocv, T_q, v_meas
    out["pred_M"] = C.search(m, sx, sy, H, Cc, soc_q, T_q, d, L, zero, dev)
    out["pred_M_ocv"] = C.search(m, sx, sy, H, Cc, soc_ocv, T_q, d, L, zero, dev)
    out["pred_W_ocv"] = C.search(m, sx, sy, WH, WC, soc_ocv, T_q, d, L, zero, dev)
    return out


CK = EXP / "chen_v266"
P = pd.concat([infer(c, CK / f"lstm_{c}.pt") for c in C.CELLS], ignore_index=True)
P.to_csv(OUT / "pred_folds.csv", index=False)
ref = pd.read_csv(EXP / "chen_v266/rows_tau5_M.csv")[["row_id", "central"]]
chk = P.merge(ref, on="row_id")
print("check pred_M vs reported central: max abs diff", float((chk.pred_M - chk.central).abs().max()), "rows", len(chk), flush=True)

s = C.stream("B"); R = C.rows_of("B", s); pick = R[R.horizon_s == 10].row_id.tolist()
P2 = infer("B", CK / "lstm_R2.pt", rows=pick); P2.to_csv(OUT / "pred_R2_B10s.csv", index=False)


def ol(D, col):
    r = D[col] / D.truth
    return dict(n=len(D), bias_median_pct=round(100 * (r.median() - 1), 1), abs_err_median_pct=round(100 * (r - 1).abs().median(), 1),
                rmse_W=round(float(np.sqrt(np.mean((D[col] - D.truth) ** 2))), 2))


rows = []
for (c, dname), g in P.groupby(["evaluation_group", "direction"]):
    for col in ("pred_M", "pred_M_ocv", "pred_W_ocv"):
        rows.append(dict(model="fold", cell=c, direction=dname, arm=col, soc_gap_median=round(float((g.soc_q - g.soc_ocv).median()), 3), **ol(g, col)))
for col in ("pred_M", "pred_M_ocv", "pred_W_ocv"):
    rows.append(dict(model="R2", cell="B", direction="discharge", arm=col, soc_gap_median=round(float((P2.soc_q - P2.soc_ocv).median()), 3), **ol(P2, col)))
S = pd.DataFrame(rows); S.to_csv(OUT / "open_loop.csv", index=False); print(S.to_string(index=False))
