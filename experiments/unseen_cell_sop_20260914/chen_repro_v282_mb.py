"""V282: train and evaluate the reference paper's LSTM SOP estimator on its own data.

Reference: Chen et al., J. Energy Storage 175 (2026) 123023. Protocol:
PROTOCOL_CHEN_REPRO_V282.md. Data come from chen_repro_v282_build.py; this file
needs only numpy and torch so it can run on the GPU box.

    train --arm L|N        5000 epochs, paper hyperparameters, a checkpoint every
                           10 epochs, drive-cycle RMSE logged but never used to
                           train or to stop
    eval  --arm L|N        Table 4 (voltage) and Table 7 (10 s SOP) for the final
                           model and for the paper's early-stopping rule

No torch.compile and no precision change. The only speed measures are keeping
the 1 Hz series on the GPU and gathering windows by index, which yields the same
numbers as materialised windows.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

SEED = 5
WINDOW = 200
HIDDEN, LAYERS, FC = 256, 2, (512, 256)
LR, BATCH, GAMMA = 1e-4, 5000, 0.1
EPOCHS, MILESTONES = 5000, (1000, 2000, 3000, 4000)
VAL_EVERY, PATIENCE = 10, 100
EVAL_CHUNK = 1250
MICRO = 1250          # M5 (2026-12-04): micro-batches on a shared GPU; same batch-5000 RMSE gradient
Q_NOM_AH = 3.0
# Paper Table 3. Data sign: discharge power and current are negative.
LIM = {"discharge": {"V": 3.2, "I": 30.0}, "charge": {"V": 4.1, "I": 5.0}}
TOL_V, TOL_I = 0.005, 0.010
P_MAX, P_MIN, MAX_IT, L_PULSE = 200.0, 0.0, 50, 10
TRAIN_ROLES = {"L": ("train_drive", "train_sop"), "N": ("train_drive",)}


class VoltageLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, HIDDEN, LAYERS, batch_first=True)
        seq, prev = [], HIDDEN
        for h in FC:
            seq += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        seq += [nn.Linear(prev, 1)]
        self.head = nn.Sequential(*seq)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

    def step(self, x, state):
        """Stateful pass: x (B, T, 3) -> voltage at every step, new state."""
        out, state = self.lstm(x, state)
        return self.head(out).squeeze(-1), state


def load(data_dir):
    z = np.load(os.path.join(data_dir, "series.npz"))
    with open(os.path.join(data_dir, "files.csv")) as f:
        files = list(csv.DictReader(f))
    for r in files:
        for k in ("file_id", "temp_C", "pulse_s", "n"):
            r[k] = int(r[k])
    return {"S": z["S"], "V": z["V"], "off": z["offsets"], "files": files}


def ends(D, roles):
    """Global index of the last sample of every 200 s window in files of these roles."""
    out = []
    for r in D["files"]:
        if r["role"] in roles and r["n"] >= WINDOW:
            out.append(D["off"][r["file_id"]] + np.arange(WINDOW - 1, r["n"]))
    return np.concatenate(out).astype(np.int64)


def scalers(D, roles):
    """Min-max over the training windows, exactly as the August MinMax computed it."""
    keep = np.zeros(len(D["V"]), bool)
    for r in D["files"]:
        if r["role"] in roles and r["n"] >= WINDOW:
            keep[D["off"][r["file_id"]]:D["off"][r["file_id"] + 1]] = True
    lo, hi = D["S"][keep].min(0), D["S"][keep].max(0)
    e = ends(D, roles)
    ylo, yhi = float(D["V"][e].min()), float(D["V"][e].max())
    rng = np.where(hi - lo == 0, 1.0, hi - lo)
    return {"lo": lo.tolist(), "rng": rng.tolist(), "ylo": ylo, "yrng": (yhi - ylo) or 1.0}


def scaled_tensors(D, sc, dev):
    S = ((D["S"] - np.array(sc["lo"], np.float32)) / np.array(sc["rng"], np.float32)).astype(np.float32)
    V = ((D["V"] - np.float32(sc["ylo"])) / np.float32(sc["yrng"])).astype(np.float32)
    return torch.from_numpy(S).to(dev), torch.from_numpy(V).to(dev)


def windowed_pred(model, S_t, e_np, dev, sc):
    offs = torch.arange(-(WINDOW - 1), 1, device=dev)
    out = []
    with torch.no_grad():
        for k in range(0, len(e_np), EVAL_CHUNK):
            b = torch.from_numpy(e_np[k:k + EVAL_CHUNK]).to(dev)
            out.append(model(S_t[b[:, None] + offs]).cpu().numpy())
    return np.concatenate(out).astype(np.float64) * sc["yrng"] + sc["ylo"]


def per_file_rmse(D, e_np, pred):
    """RMSE (mV) of every file whose windows are in e_np; pooled RMSE too."""
    fid = np.searchsorted(D["off"], e_np, side="right") - 1
    err = pred - D["V"][e_np].astype(np.float64)
    res = {int(f): float(np.sqrt(np.mean(err[fid == f] ** 2)) * 1000) for f in np.unique(fid)}
    return res, float(np.sqrt(np.mean(err ** 2)) * 1000)


# --------------------------------------------------------------------------- train
def train(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(args.threads)
    dev = "cuda"
    D = load(args.data)
    roles = TRAIN_ROLES[args.arm]
    run = os.path.join(args.out, args.arm)
    os.makedirs(os.path.join(run, "ckpt"), exist_ok=True)
    sc = scalers(D, roles)
    with open(os.path.join(run, "scalers.json"), "w") as f:
        json.dump(sc, f)
    S_t, V_t = scaled_tensors(D, sc, dev)
    e_tr = torch.from_numpy(ends(D, roles)).to(dev)
    e_va = ends(D, ("test_drive",))
    offs = torch.arange(-(WINDOW - 1), 1, device=dev)
    n = len(e_tr)

    model = VoltageLSTM().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    miles = list(MILESTONES) if args.epochs == EPOCHS else [int(args.epochs * f) for f in (0.2, 0.4, 0.6, 0.8)]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=miles, gamma=GAMMA)
    start = 1
    last = os.path.join(run, "last.pt")
    if os.path.exists(last):                       # resume after an interruption
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["cpu_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start = ck["epoch"] + 1
    nparam = sum(p.numel() for p in model.parameters())
    log = open(os.path.join(run, "train.log"), "a")
    mf = os.path.join(run, "metrics.csv")
    new = not os.path.exists(mf)
    mcsv = open(mf, "a", newline="")
    mw = csv.writer(mcsv)
    if new:
        mw.writerow(["epoch", "train_rmse_scaled", "val_pooled_mV", "val_mean24_mV", "lr", "sec_epoch", "gpu_peak_GB"])
    msg = (f"arm {args.arm}: train windows {n:,}, val windows {len(e_va):,}, params {nparam:,}, "
           f"epochs {start}..{args.epochs}, device {torch.cuda.get_device_name(0)}")
    print(msg); log.write(msg + "\n"); log.flush()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(start, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n).to(dev, non_blocking=True)
        tot = torch.zeros((), device=dev)
        for k in range(0, n, BATCH):
            b = e_tr[perm[k:k + BATCH]]
            N = len(b)
            opt.zero_grad(set_to_none=True)
            sse = torch.zeros((), device=dev)
            for j in range(0, N, MICRO):              # exact gradient of the batch RMSE, accumulated over micro-batches
                bb = b[j:j + MICRO]
                part = ((model(S_t[bb[:, None] + offs]) - V_t[bb]) ** 2).sum()
                (part / N).backward()
                sse += part.detach()
            loss = torch.sqrt(sse / N)
            for p in model.parameters():              # d sqrt(m)/d theta = (dm/d theta) / (2 sqrt(m))
                if p.grad is not None:
                    p.grad.mul_(0.5 / loss)
            opt.step()
            tot += loss.detach() * N
        tr = tot.item() / n
        sched.step()
        sec = time.time() - t0
        if ep % VAL_EVERY == 0 or ep == 1:
            model.eval()
            pred = windowed_pred(model, S_t, e_va, dev, sc)
            per, pooled = per_file_rmse(D, e_va, pred)
            mean24 = float(np.mean(list(per.values())))
            peak = torch.cuda.max_memory_allocated() / 1e9
            mw.writerow([ep, f"{tr:.6f}", f"{pooled:.4f}", f"{mean24:.4f}", f"{sched.get_last_lr()[0]:.1e}", f"{sec:.2f}", f"{peak:.2f}"])
            mcsv.flush()
            torch.save(model.state_dict(), os.path.join(run, "ckpt", f"ep{ep:04d}.pt"))
            line = f"ep {ep:4d} train {tr:.5f} val {pooled:7.2f} mV mean24 {mean24:7.2f} mV lr {sched.get_last_lr()[0]:.1e} {sec:.1f}s/ep peak {peak:.1f}GB"
            log.write(line + "\n"); log.flush()
            if args.pilot:
                print(f"ep {ep} {sec:.1f}s/ep peak {peak:.1f}GB")    # no accuracy in the pilot
        if ep % 50 == 0 or ep == args.epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep, "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, last)
    log.write("done\n"); log.close(); mcsv.close()


# --------------------------------------------------------------------------- eval
def paper_rule_epoch(metrics):
    """Best checkpoint under the paper's rule: stop after 100 checks without a gain."""
    best, best_ep, bad = float("inf"), None, 0
    # a resumed run re-logs the checks after its last full save; keep the latest
    metrics = list({int(r["epoch"]): r for r in metrics}.values())
    metrics.sort(key=lambda r: int(r["epoch"]))
    for r in metrics:
        v = float(r["val_pooled_mV"])
        if v < best - 1e-6:
            best, best_ep, bad = v, int(r["epoch"]), 0
        else:
            bad += 1
        if bad >= PATIENCE:
            return best_ep, int(r["epoch"])
    return best_ep, None


def stateful_voltage(model, S_t, D, fid, dev, sc):
    a, b = int(D["off"][fid]), int(D["off"][fid + 1])
    with torch.no_grad():
        v, _ = model.step(S_t[a:b][None], None)
    return v[0].cpu().numpy().astype(np.float64) * sc["yrng"] + sc["ylo"]


def states_at(model, S_t, D, fid, idx, dev):
    """LSTM state just before each sample index (measured inputs from file start)."""
    a = int(D["off"][fid])
    out, state, pos = {}, None, 0
    with torch.no_grad():
        for i in sorted(set(idx)):
            if i > pos:
                _, state = model.step(S_t[a + pos:a + i][None], state)
                pos = i
            out[i] = (state[0].clone(), state[1].clone())
    return out


def search(model, h, c, soc0, T0, direction, sc, dev):
    """Batched binary search of the paper's section 2.2 from saved states."""
    B = len(soc0)
    lim = LIM[direction]
    sign = -1.0 if direction == "discharge" else 1.0
    lo = torch.full((B,), P_MIN, device=dev, dtype=torch.float64)
    hi = torch.full((B,), P_MAX, device=dev, dtype=torch.float64)
    cand = (lo + hi) / 2
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    out = torch.zeros(B, device=dev, dtype=torch.float64)
    ok_last = torch.zeros(B, device=dev, dtype=torch.float64)
    iters = torch.zeros(B, dtype=torch.int64, device=dev)
    vend = torch.zeros(B, device=dev, dtype=torch.float64)
    iend = torch.zeros(B, device=dev, dtype=torch.float64)
    lo_s = torch.tensor(sc["lo"], device=dev, dtype=torch.float32)
    rng_s = torch.tensor(sc["rng"], device=dev, dtype=torch.float32)
    soc0 = torch.as_tensor(soc0, device=dev, dtype=torch.float64)
    T0 = torch.as_tensor(T0, device=dev, dtype=torch.float32)
    with torch.no_grad():
        for it in range(MAX_IT):
            st = (h.clone(), c.clone())
            soc = soc0.clone()
            P = sign * cand
            for _ in range(L_PULSE):
                x = torch.stack([soc.float(), T0, P.float()], 1)
                x = ((x - lo_s) / rng_s)[:, None, :]
                v, st = model.step(x, st)
                V = v[:, 0].double() * sc["yrng"] + sc["ylo"]
                I = P / torch.clamp(V, min=0.5)
                soc = soc + I / (3600.0 * Q_NOM_AH)
            if direction == "discharge":
                viol = (V < lim["V"] - TOL_V) | (-I > lim["I"] + TOL_I)
                at = (~viol) & (((V - lim["V"]).abs() <= TOL_V) | ((-I - lim["I"]).abs() <= TOL_I))
            else:
                viol = (V > lim["V"] + TOL_V) | (I > lim["I"] + TOL_I)
                at = (~viol) & (((V - lim["V"]).abs() <= TOL_V) | ((I - lim["I"]).abs() <= TOL_I))
            act = ~done
            newly = act & at
            out[newly], vend[newly], iend[newly] = cand[newly], V[newly], I[newly]
            iters[act] += 1
            done |= newly
            up = act & ~at & ~viol
            ok_last[up] = cand[up]
            hi = torch.where(act & viol, cand, hi)
            lo = torch.where(up, cand, lo)
            if bool(done.all()):
                break
            cand = torch.where(done, cand, (lo + hi) / 2)
        fall = ~done
        out[fall] = ok_last[fall]
    return out.cpu().numpy(), done.cpu().numpy(), iters.cpu().numpy(), vend.cpu().numpy(), iend.cpu().numpy()


def evaluate(model, D, sc, truth, dev, tag, outdir):
    S_t, _ = scaled_tensors(D, sc, dev)
    model.eval()
    # Table 4
    t4 = []
    e_va = ends(D, ("test_drive",))
    per_w, pooled_w = per_file_rmse(D, e_va, windowed_pred(model, S_t, e_va, dev, sc))
    for r in D["files"]:
        if r["role"] != "test_drive":
            continue
        v = stateful_voltage(model, S_t, D, r["file_id"], dev, sc)
        a, b = int(D["off"][r["file_id"]]), int(D["off"][r["file_id"] + 1])
        err = v - D["V"][a:b].astype(np.float64)
        t4.append({"file": r["name"], "temp_C": r["temp_C"], "windowed_mV": per_w[r["file_id"]],
                   "stateful_mV": float(np.sqrt(np.mean(err[WINDOW - 1:] ** 2)) * 1000),
                   "stateful_all_mV": float(np.sqrt(np.mean(err ** 2)) * 1000)})
    # Table 7
    rows = []
    for fid in sorted({int(t["file_id"]) for t in truth}):
        ent = [t for t in truth if int(t["file_id"]) == fid]
        st = states_at(model, S_t, D, fid, [int(t["start_idx"]) for t in ent], dev)
        for direction in ("discharge", "charge"):
            sub = [t for t in ent if t["direction"] == direction]
            if not sub:
                continue
            h = torch.cat([st[int(t["start_idx"])][0] for t in sub], 1)
            c = torch.cat([st[int(t["start_idx"])][1] for t in sub], 1)
            a = int(D["off"][fid])
            soc0 = [float(D["S"][a + int(t["start_idx"]) - 1, 0]) for t in sub]
            T0 = [float(D["S"][a + int(t["start_idx"]) - 1, 1]) for t in sub]
            pred, conv, its, ve, ie = search(model, h, c, soc0, T0, direction, sc, dev)
            for t, p, cv, k, v_, i_ in zip(sub, pred, conv, its, ve, ie):
                truth_mag = abs(float(t["truth_W"]))
                rows.append({"temp_C": int(t["temp_C"]), "soc_pt": int(t["soc_pt"]), "direction": direction,
                             "truth_W": truth_mag, "pred_W": float(p), "err_W": float(p) - truth_mag,
                             "converged": bool(cv), "iterations": int(k), "V_end": float(v_), "I_end": float(i_),
                             "match": t["match"]})
    os.makedirs(outdir, exist_ok=True)
    for name, rr in ((f"table4_{tag}.csv", t4), (f"table7_rows_{tag}.csv", rows)):
        with open(os.path.join(outdir, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader(); w.writerows(rr)
    err = np.array([r["err_W"] for r in rows])
    temps = sorted({r["temp_C"] for r in rows})
    by_t = {t: float(np.sqrt(np.mean([r["err_W"] ** 2 for r in rows if r["temp_C"] == t]))) for t in temps}
    by_d = {d: float(np.sqrt(np.mean([r["err_W"] ** 2 for r in rows if r["direction"] == d]))) for d in ("discharge", "charge")}
    return {
        "table4_mean24_stateful_mV": float(np.mean([r["stateful_mV"] for r in t4])),
        "table4_mean24_windowed_mV": float(np.mean([r["windowed_mV"] for r in t4])),
        "table4_pooled_windowed_mV": pooled_w,
        "table7_rmse_by_temp_W": by_t,
        "table7_overall_pooled_W": float(np.sqrt(np.mean(err ** 2))),
        "table7_mean_of_temps_W": float(np.mean(list(by_t.values()))),
        "table7_rmse_by_direction_W": by_d,
        "table7_entries": len(rows),
        "table7_not_converged": int(sum(not r["converged"] for r in rows)),
        "table7_bias_median_W": float(np.median(err)),
    }


def evaluate_arm(args):
    torch.set_num_threads(args.threads)
    dev = "cuda"
    D = load(args.data)
    with open(os.path.join(args.data, "sop_truth.csv")) as f:
        truth = list(csv.DictReader(f))
    run = os.path.join(args.out, args.arm)
    with open(os.path.join(run, "scalers.json")) as f:
        sc = json.load(f)
    with open(os.path.join(run, "metrics.csv")) as f:
        metrics = list(csv.DictReader(f))
    model = VoltageLSTM().to(dev)
    res = {}
    if args.pilot:
        ck = sorted(glob.glob(os.path.join(run, "ckpt", "ep*.pt")))[-1]
        picks = {"pilot": (int(os.path.basename(ck)[2:6]), None)}
    else:
        best_ep, stop_ep = paper_rule_epoch(metrics)
        picks = {"final": (args.epochs, None), "paper_rule": (best_ep, stop_ep)}
    for tag, (ep, stop) in picks.items():
        model.load_state_dict(torch.load(os.path.join(run, "ckpt", f"ep{ep:04d}.pt"), map_location=dev))
        t0 = time.time()
        r = evaluate(model, D, sc, truth, dev, tag, os.path.join(args.out, "eval", args.arm))
        r.update({"epoch": ep, "paper_rule_stop_epoch": stop, "eval_sec": time.time() - t0})
        if args.pilot:                             # pipeline check only, no accuracy kept
            r = {k: r[k] for k in ("epoch", "table7_entries", "eval_sec")}
            print(f"pilot eval ran: {r['table7_entries']} SOP entries, {len(D['files'])} files, {r['eval_sec']:.0f}s")
        res[tag] = r
    with open(os.path.join(args.out, "eval", args.arm, "summary.json" if not args.pilot else "pilot_summary.json"), "w") as f:
        json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--arm", choices=["L", "N"], required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate_arm(args)


if __name__ == "__main__":
    main()
