"""V282 data build: the reference paper's own data, limits and split.

Reference: Chen et al., J. Energy Storage 175 (2026) 123023. Protocol:
PROTOCOL_CHEN_REPRO_V282.md. Runs locally (raw data and analysis/data30t.py live
here) and writes a self-contained data folder that the GPU box trains from.

WHICH SOP FILES ARE THE PAPER'S
    RPCWBY Test#3 holds two Samsung 30T campaigns. The Channel 1 campaign (our
    benchmark cell B) used a 2.55 V floor; the Channel 5 campaign under
    Samsung30T_old used 3.2-4.1 V and -5..30 A, the limits of the paper's Table
    3, and the dataset's own SOP workbook has a sheet for it. Within that
    campaign some temperatures were run twice, so for every (temperature, pulse
    length) the file is chosen as the one whose pulses reproduce the workbook's
    SOP values (|dP| <= 0.05 W). No model output is involved in the choice.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
S30T = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(S30T, "analysis"))
from data30t import (DRIVE_CYCLES, load_meas_mat, load_test3_csv,  # noqa: E402
                     mendeley_files, resample_1hz, test3_index)

ZIP = os.path.join(S30T, "raw", "RPCWBY", "3_Test_3.zip")
XLSX = os.path.join(S30T, "raw", "RPCWBY", "0_SOP_summary.xlsx")
MENDELEY = os.path.join(S30T, "raw", "Mendeley")
TEMPS = (-20, -10, 0, 10, 25, 40)
# Column offset of each pulse-length block in the Samsung30T_old sheet, and the
# row where each temperature block starts (header row; data begin two rows on).
BLOCK_COL = {2: 0, 10: 13, 30: 26}
MATCH_TOL_W = 0.05
WINDOW = 200


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sheet():
    """Truth table of the Samsung30T_old sheet: {(temp, L): [entry, ...]}."""
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    rows = list(wb["Samsung30T_old"].iter_rows(values_only=True))
    starts = {}
    for i, r in enumerate(rows):
        for v in r[:1]:
            if isinstance(v, str) and "degC" in v:
                t = int(v.split("degC")[0].replace("n", "-"))
                starts[t] = i
    assert sorted(starts) == sorted(TEMPS), starts
    out = {}
    for t, r0 in starts.items():
        for L, c0 in BLOCK_COL.items():
            ents = []
            for r in rows[r0 + 2:r0 + 22]:
                if r is None or len(r) <= c0 or not isinstance(r[c0], (int, float)):
                    continue
                for key, k in (("discharge", c0 + 1), ("charge", c0 + 7)):
                    v = r[k] if len(r) > k else None
                    if isinstance(v, (int, float)) and v != 0:
                        ents.append({"soc_pt": int(round(r[c0])), "direction": key, "truth_W": float(v),
                                     "sheet_I": r[k + 2], "sheet_V": r[k + 3]})
            out[(t, L)] = ents
    return out


def pulses(d, L):
    """Power pulses whose length matches the pulse length L.

    A pulse that reaches the 30 A limit is held at that current, so its power
    sags by a few per cent over the pulse; a 2 % constant-power test split those
    pulses and lost the 100 % SOC discharge points. Hence the 10 % band. Tiny
    charge pulses near 4.1 V (0.09 W at 40 degC, 95 % SOC) need the low floor.
    """
    t, P, V, I = d["t"], d["P"], d["V"], d["I"]
    ok = np.isfinite(P) & np.isfinite(V) & np.isfinite(I)
    act = ok & (np.abs(P) > 0.03) & (np.abs(I) > 0.005)
    out, i, n = [], 0, len(P)
    while i < n:
        if act[i]:
            j = i
            while (j + 1 < n and act[j + 1] and np.sign(P[j + 1]) == np.sign(P[i])
                   and abs(P[j + 1] - P[i]) < max(0.10 * abs(P[i]), 0.3)):
                j += 1
            if L - 1.5 <= t[j] - t[i] <= L + 0.5:
                out.append({"i0": i, "i1": j, "P": float(np.median(P[i:j + 1]))})
            i = j + 1
        else:
            i += 1
    return out


def intervals(d):
    """Breakpoint intervals, separated by the long discharges between SOC points."""
    t, I, st = d["t"], d["I"], d["step"]
    b = np.flatnonzero(np.diff(st) != 0) + 1
    s0, e0 = np.r_[0, b], np.r_[b, len(st)]
    segs = [(s, e) for s, e in zip(s0, e0) if t[e - 1] - t[s] > 60 and np.nanmean(I[s:e]) < -0.3]
    return list(zip([0] + [e for _, e in segs], [s for s, _ in segs] + [len(t)]))


def label_pulses(d, ps):
    """Attach the breakpoint interval and its 5 %-step SOC label to each pulse."""
    soc = d["SOC"]
    for k, (a, b) in enumerate(intervals(d)):
        inside = [p for p in ps if a <= p["i0"] < b]
        if not inside:
            continue
        s = soc[max(inside[0]["i0"] - 1, 0)]
        lab = int(round(s * 100 / 5.0) * 5) if np.isfinite(s) else None
        for p in inside:
            p["interval"], p["label"] = k, lab
    return ps


def match_count(ps, ents):
    Ps = np.array([p["P"] for p in ps]) if ps else np.zeros(0)
    if not len(Ps):
        return 0
    return int(sum(np.min(np.abs(Ps - e["truth_W"])) <= MATCH_TOL_W for e in ents))


def clean(d):
    """Drop non-finite rows, as the August reproduction did."""
    ok = np.isfinite(d["SOC"]) & np.isfinite(d["T"]) & np.isfinite(d["P"]) & np.isfinite(d["V"])
    out = {k: (v[ok] if isinstance(v, np.ndarray) and len(v) == len(ok) else v) for k, v in d.items()}
    return out, int((~ok).sum())


def search_starts(d, ents):
    """For each truth entry, the sample index where the tester began that search."""
    ps = label_pulses(d, pulses(d, 10))
    rows = []
    for e in ents:
        sign = -1 if e["direction"] == "discharge" else 1
        same = [p for p in ps if np.sign(p["P"]) == sign and p.get("label") is not None]
        cand = [p for p in same if abs(p["P"] - e["truth_W"]) <= MATCH_TOL_W and abs(p["label"] - e["soc_pt"]) <= 5]
        how = "value"
        if cand:
            fin = min(cand, key=lambda p: (abs(p["P"] - e["truth_W"]), -p["i0"]))
        else:
            lab = [p for p in same if p["label"] == e["soc_pt"]]
            if not lab:
                rows.append({**e, "match": "none"})
                continue
            last_iv = max(p["interval"] for p in lab)
            fin = [p for p in lab if p["interval"] == last_iv][-1]
            how = "label"
        first = min((p for p in same if p["interval"] == fin["interval"]), key=lambda p: p["i0"])
        i0 = first["i0"]
        rows.append({**e, "match": how, "final_pulse_W": fin["P"], "final_minus_truth_W": fin["P"] - e["truth_W"],
                     "n_pulses": sum(1 for p in same if p["interval"] == fin["interval"]),
                     "start_idx": i0, "soc_at_start": float(d["SOC"][i0 - 1]), "T_at_start": float(d["T"][i0 - 1])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "chen_repro_v282", "data"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sheet = read_sheet()
    idx = [(m, meta) for m, meta in test3_index(ZIP) if "Samsung30T_old" in m and meta["channel"] == "5"]

    # 1. choose the paper's SOP file for every (temperature, pulse length)
    choice, scores = {}, []
    loaded = {}
    for (t, L), ents in sorted(sheet.items()):
        cands = [(m, meta) for m, meta in idx if meta["temp_C"] == t and meta["pulse_s"] == L]
        best = None
        for m, meta in cands:
            if m not in loaded:
                loaded[m] = load_test3_csv(ZIP, m)
            n = match_count(pulses(loaded[m], L), ents)
            scores.append({"temp_C": t, "pulse_s": L, "member": m, "matches": n, "entries": len(ents)})
            if best is None or n > best[1]:
                best = (m, n)
        choice[(t, L)] = best[0]

    # 2. series: drive cycles (Mendeley, 1 Hz) and the chosen SOP runs
    series, meta_rows = [], []

    def add(name, role, temp, plen, d):
        series.append(d)
        meta_rows.append({"file_id": len(meta_rows), "name": name, "role": role, "temp_C": temp, "pulse_s": plen, "n": len(d["V"])})

    for p, info in mendeley_files(MENDELEY, kinds=DRIVE_CYCLES):
        d = resample_1hz(load_meas_mat(p))
        role = "train_drive" if info["tag"].startswith("Mixed") else "test_drive"
        add(info["file"], role, info["temp_C"], 0, d)
    dropped = {}
    truth_rows = []
    for (t, L), m in sorted(choice.items()):
        d, nbad = clean(loaded[m])
        dropped[m] = nbad
        role = "test_sop" if L == 10 else "train_sop"
        fid = len(meta_rows)
        add(m.split("/")[-1], role, t, L, d)
        if L == 10:
            for r in search_starts(d, sheet[(t, L)]):
                truth_rows.append({"file_id": fid, "temp_C": t, **r})

    # 3. write
    off = np.r_[0, np.cumsum([len(d["V"]) for d in series])]
    S = np.concatenate([np.stack([d["SOC"], d["T"], d["P"]], 1) for d in series]).astype(np.float32)
    V = np.concatenate([d["V"] for d in series]).astype(np.float32)
    np.savez(os.path.join(args.out, "series.npz"), S=S, V=V, offsets=off.astype(np.int64))
    with open(os.path.join(args.out, "files.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0]))
        w.writeheader(); w.writerows(meta_rows)
    keys = ["file_id", "temp_C", "soc_pt", "direction", "truth_W", "sheet_I", "sheet_V", "match", "final_pulse_W",
            "final_minus_truth_W", "n_pulses", "start_idx", "soc_at_start", "T_at_start"]
    with open(os.path.join(args.out, "sop_truth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in truth_rows:
            w.writerow({k: r.get(k, "") for k in keys})
    with open(os.path.join(args.out, "file_choice.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]) + ["chosen"])
        w.writeheader()
        for s in scores:
            w.writerow({**s, "chosen": choice[(s["temp_C"], s["pulse_s"])] == s["member"]})

    def wins(role):
        return int(sum(max(r["n"] - WINDOW + 1, 0) for r in meta_rows if r["role"] == role))

    dt = {}
    for r, d in zip(meta_rows, series):
        if r["role"].endswith("sop"):
            g = np.diff(d["t"])
            dt[r["name"]] = {"median": float(np.median(g)), "n_gt_1p5s": int((g > 1.5).sum()), "max": float(g.max())}
    summ = {
        "files": {role: sum(r["role"] == role for r in meta_rows) for role in ("train_drive", "test_drive", "train_sop", "test_sop")},
        "windows": {role: wins(role) for role in ("train_drive", "test_drive", "train_sop", "test_sop")},
        "chosen_sop_files": {f"{t}C_{L}s": m.split("/")[-1] for (t, L), m in sorted(choice.items())},
        "dropped_nonfinite_rows": {k.split("/")[-1]: v for k, v in dropped.items() if v},
        "truth_entries": len(truth_rows),
        "truth_by_match": {k: sum(r["match"] == k for r in truth_rows) for k in ("value", "label", "none")},
        "sop_dt": dt,
        "raw_sha256": {"3_Test_3.zip": sha256(ZIP), "0_SOP_summary.xlsx": sha256(XLSX)},
        "series_sha256": sha256(os.path.join(args.out, "series.npz")),
    }
    with open(os.path.join(args.out, "build.json"), "w") as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: summ[k] for k in ("files", "windows", "chosen_sop_files", "dropped_nonfinite_rows", "truth_entries", "truth_by_match")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
