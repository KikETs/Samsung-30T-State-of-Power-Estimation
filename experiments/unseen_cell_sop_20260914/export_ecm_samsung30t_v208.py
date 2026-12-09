"""Export the Samsung INR21700-30T ECM table (v208 common schema).

WHERE THE NUMBERS COME FROM
    analysis/mendeley_ecm.csv - 2RC Thevenin fits of the HPPC pulses of the
    FRESH Kollmeyer/Mendeley 30T cell (McMaster, Digatron, one new 3 Ah cell
    taken through six chamber temperatures). That cell is NOT an RPCWBY cell, so
    using it as the parameter source keeps the later RPCWBY SOP evaluation
    honest.

HOW THOSE FITS WERE MADE (analysis/mendeley_ecm.py + uypydj_ecm.fit_rc)
    * only the monotone HPPC sweep is kept (everything after the first |dAh|>0.5
      jump - the final recharge - is cut), so the Ah counter stays a depth from
      full;
    * a pulse is a contiguous run of |I| > 1 A (uypydj_hppc_resistance.find_pulses);
    * the fit is  dV(t) = I * (R0 + SUM_k Rk (1 - exp(-t/tau_k))),  k = 1..2,
      with t measured from the FIRST IN-PULSE SAMPLE  t[a]  and
      dV(t) = V(t) - V[a-1], i.e. the reference voltage is the LAST SAMPLE
      BEFORE the step (`V_pre_V`);
    * I carries its sign - discharge is negative - so every fitted R is positive
      and a discharge gives dV < 0. The same sign convention is exported here:
      I_A < 0 for discharge, and V(t) = ocv + I_A * Reff(t) with Reff > 0;
    * pulses whose preceding rest is < 30 s, that carry < 20 samples, or whose
      fit residual exceeds 5 mV were already rejected upstream;
    * SOC = 1 + Ah/3.0, a depth from full on the RATED 3.0 Ah capacity - this
      project's convention everywhere (data30t.Q_RATED_AH). It is NOT normalised
      by the temperature-dependent usable capacity.

WHAT THIS SCRIPT ADDS
    1. unit conversion mOhm -> Ohm (R0/R1/R2 divided by 1000); tau stays in s;
    2. the SOC column snapped to the protocol's own grid (1.00, 0.95, 0.90,
       0.80 ... 0.20, 0.15, 0.10, 0.025) - the raw values differ from it by at
       most 6e-4 SOC because each pulse moves a little charge;
    3. c_rate = |I_A| / 3.0 A rated, so I_A = c_rate * capacity_Ah holds by
       construction with capacity_Ah = 3.0;
    4. an OCV table per (T, SOC): the pre-pulse voltage of the LONGEST-RESTED
       pulse in each SOC group. Inside a group the pre-pulse voltages spread by
       11 mV (median) because the later pulses start from a partly polarised
       state; the first pulse after the SOC step has rested 600-5500 s and is
       the settled one;
    5. per-row provenance and defect flags in `notes` (measured pre-pulse
       voltage, rest, protocol rank, current ripple for CV-clamped pulses,
       parameters sitting on a fit bound).

VALIDATION (--validate, default on)
    Every exported pulse is replayed against the RAW Mendeley .mat files:
      A. own-row replay - V(t) = V_pre_meas + I_meas * Reff_row(t); this checks
         the export and the unit conversion, and should land at the fit residual.
      B. leave-one-SOC-out replay - the pulse's whole SOC group is removed from
         the table, SOC is recovered by inverting the OCV table on the measured
         pre-pulse voltage, and Reff is interpolated in SOC from the neighbouring
         groups at the same temperature, direction and C-rate. This is the number
         that says what the table is worth at a SOC it was not fitted at.
    Errors are reported at 2 s and 10 s into the pulse.

USAGE
    python export_ecm_samsung30t_v208.py [--no-validate]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.abspath(os.path.join(HERE, "..", "..", "analysis"))
RAW = os.path.abspath(os.path.join(HERE, "..", "..", "raw", "Mendeley"))
SRC = os.path.join(ANALYSIS, "mendeley_ecm.csv")
OUTDIR = os.path.join(HERE, "ecm_tables_v208")

sys.path.insert(0, ANALYSIS)
from data30t import Q_RATED_AH, load_meas_mat            # noqa: E402
from uypydj_hppc_resistance import find_pulses, rank_pulses  # noqa: E402

CELL_MODEL = "Samsung_INR21700-30T"
SOURCE_CELL = "Mendeley_Kollmeyer_30T_fresh"
TEMPS = (-20, -10, 0, 10, 25, 40)
# The protocol's own SOC ladder (readme: 100, 95, 90, 80, 70 ... 20, 15, 10,
# 2.5 %). Snapping is refused if a raw value is further than this from it.
SOC_GRID = np.array([0.025, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                     0.60, 0.70, 0.80, 0.90, 0.95, 1.00])
SOC_SNAP_TOL = 0.01
# fit bounds from uypydj_ecm.fit_rc - a parameter sitting on one is not identified
TAU_HI, R_LO, R_HI = 3000.0, 1e-5, 0.2
TAU2_BOUND_MOHM = R_LO * 1000 * 1.05          # R2 pinned at its lower bound
RIPPLE_FLAG = 0.05                            # |I - median I| / |median I|
EVAL_TAUS = (2.0, 10.0)


# --------------------------------------------------------------------------
# raw-file helpers (pulse geometry, current ripple, measured capacity)
# --------------------------------------------------------------------------
def hppc_path(temp: int) -> str:
    p = sorted(glob.glob(os.path.join(RAW, f"{temp}degC", "*HPPC*.mat")))
    if not p:
        raise FileNotFoundError(f"no HPPC file for {temp} degC under {RAW}")
    return p[0]


def load_sweep(path: str) -> dict:
    """The monotone part of an HPPC file, cut exactly as mendeley_ecm.py cuts it."""
    r = load_meas_mat(path)
    Ah = r["Ah"]
    jump = np.flatnonzero(np.abs(np.diff(Ah)) > 0.5)
    end = int(jump[0]) + 1 if len(jump) else len(Ah)
    return {k: r[k][:end] for k in ("t", "V", "I", "Ah", "T")}


def pulse_index(temp: int) -> dict:
    """{(SOC rounded as in the csv, direction, rank): pulse facts} for one file."""
    d = load_sweep(hppc_path(temp))
    t, V, I, Ah = d["t"], d["V"], d["I"], d["Ah"]
    out, prev_end = {}, None
    for (a, b, _grp, rank) in rank_pulses(find_pulses(t, I), t, I, Ah):
        rest = (t[a] - t[prev_end - 1]) if prev_end else 1e9
        prev_end = b
        if a == 0:
            continue
        ip = float(np.median(I[a:b]))
        key = (round(1.0 + float(Ah[a]) / Q_RATED_AH, 4),
               "discharge" if ip < 0 else "charge", int(rank))
        out[key] = {
            "a": a, "b": b, "I_med": ip, "V_pre": float(V[a - 1]),
            "t_rel": t[a:b] - t[a], "V": V[a:b],
            "ripple": float(np.max(np.abs(I[a:b] - ip)) / max(abs(ip), 1e-9)),
            "rest_s": float(rest), "dur_s": float(t[b - 1] - t[a]),
        }
    return out


def measured_1c_capacity() -> dict:
    """Ah delivered by the 1C capacity test at each chamber temperature."""
    cap = {}
    for temp in TEMPS:
        vals = []
        for p in sorted(glob.glob(os.path.join(RAW, f"{temp}degC", "*Cap_1C*.mat"))):
            try:
                vals.append(abs(float(load_meas_mat(p)["Ah"].min())))
            except Exception:                              # noqa: BLE001
                continue
        if vals:
            cap[temp] = float(np.mean(vals))
    return cap


# --------------------------------------------------------------------------
# table construction
# --------------------------------------------------------------------------
def reff(row, tau):
    """R0 + SUM Rk (1 - exp(-tau/tau_k)) in Ohm, from an exported row."""
    return (row["R0_ohm"]
            + row["R1_ohm"] * (1.0 - np.exp(-tau / row["tau1_s"]))
            + row["R2_ohm"] * (1.0 - np.exp(-tau / row["tau2_s"])))


def build(src: pd.DataFrame, pulses: dict, cap1c: dict):
    d = src.copy()

    # --- SOC snapped to the protocol grid -------------------------------
    j = np.abs(d.SOC.values[:, None] - SOC_GRID[None, :]).argmin(1)
    off = np.abs(d.SOC.values - SOC_GRID[j])
    if off.max() > SOC_SNAP_TOL:
        raise SystemExit(f"SOC {off.max():.4f} away from the protocol grid")
    d["soc"] = SOC_GRID[j]
    d["max_soc_snap"] = off

    # --- OCV per (T, soc): the longest-rested pulse in the group ---------
    ocv_rows, ocv_lut = [], {}
    for (temp, soc), g in d.groupby(["temp_set_C", "soc"]):
        k = g.rest_before_s.idxmax()
        ocv_lut[(temp, soc)] = float(g.loc[k, "V_pre_V"])
        ocv_rows.append({
            "cell_model": CELL_MODEL, "source_cell": SOURCE_CELL,
            "T_nominal_C": int(temp), "soc": round(float(soc), 4),
            "ocv_V": round(float(g.loc[k, "V_pre_V"]), 5),
        })
    ocv = pd.DataFrame(ocv_rows).sort_values(["T_nominal_C", "soc"])

    # --- main table ------------------------------------------------------
    d["c_rate"] = (d.I_A.abs() / Q_RATED_AH).round(3)
    d = d.sort_values(["temp_set_C", "soc", "direction", "c_rate",
                       "rest_before_s"])
    dup = d.duplicated(["temp_set_C", "soc", "direction", "c_rate"], keep="last")
    dropped = d[dup].copy()
    d = d[~dup]

    rows = []
    for _, r in d.iterrows():
        temp = int(r.temp_set_C)
        key = (round(float(r.SOC), 4), r.direction, int(r.rate_rank))
        p = pulses[temp].get(key)
        flags = []
        if p is not None and p["ripple"] > RIPPLE_FLAG:
            # the cycler hit the 4.2 V / 2.5 V rail and clamped the current, so
            # the "step" is not a clean step - the R/tau split is then soft
            flags.append(f"I_ripple={p['ripple']*100:.0f}%")
        if r.tau2_s >= TAU_HI * 0.999:
            flags.append("tau2_at_upper_bound")
        if r.R2_mOhm <= TAU2_BOUND_MOHM:
            flags.append("R2_at_lower_bound")
        if r.R1_mOhm >= R_HI * 1000 * 0.999:
            flags.append("R1_at_upper_bound")
        nd = dropped[(dropped.temp_set_C == temp) & (dropped.soc == r.soc)
                     & (dropped.direction == r.direction)
                     & (dropped.c_rate == r.c_rate)]
        if len(nd):
            flags.append("dup_c_rate_dropped=" + "|".join(
                f"rank{int(x)}" for x in nd.rate_rank))
        notes = (f"rank={int(r.rate_rank)};rest_s={r.rest_before_s:.0f};"
                 f"n={int(r.n_points)};vpre={r.V_pre_V:.5f};"
                 f"cap1C_meas_Ah={cap1c.get(temp, float('nan')):.3f}")
        if flags:
            notes += ";" + ";".join(flags)
        rows.append({
            "_rawkey": key,                  # dropped before the csv is written
            "cell_model": CELL_MODEL,
            "source_cell": SOURCE_CELL,
            "source_file": r.file,
            "T_nominal_C": temp,
            "T_measured_C": round(float(r.T_cell_C), 2),
            "soc": round(float(r.soc), 4),
            "direction": r.direction,
            "c_rate": round(float(r.c_rate), 3),
            "I_A": round(float(r.I_A), 3),
            "ocv_V": round(ocv_lut[(temp, r.soc)], 5),
            "R0_ohm": round(float(r.R0_mOhm) / 1000.0, 7),
            "R1_ohm": round(float(r.R1_mOhm) / 1000.0, 7),
            "tau1_s": round(float(r.tau1_s), 4),
            "R2_ohm": round(float(r.R2_mOhm) / 1000.0, 7),
            "tau2_s": round(float(r.tau2_s), 4),
            "capacity_Ah": Q_RATED_AH,
            "fit_rmse_mV": round(float(r.fit_rmse_mV), 4),
            "notes": notes,
        })
    tab = pd.DataFrame(rows).sort_values(
        ["T_nominal_C", "soc", "direction", "c_rate"]).reset_index(drop=True)
    return tab, ocv, dropped, float(off.max())


COLS = ["cell_model", "source_cell", "source_file", "T_nominal_C",
        "T_measured_C", "soc", "direction", "c_rate", "I_A", "ocv_V",
        "R0_ohm", "R1_ohm", "tau1_s", "R2_ohm", "tau2_s", "capacity_Ah",
        "fit_rmse_mV", "notes"]


# --------------------------------------------------------------------------
# validation: replay raw pulses with the exported table
# --------------------------------------------------------------------------
def soc_from_ocv(ocv: pd.DataFrame, temp: int, v: float):
    g = ocv[ocv.T_nominal_C == temp].sort_values("soc")
    s, o = g.soc.values, g.ocv_V.values
    if np.any(np.diff(o) <= 0):                    # must be invertible
        return np.nan
    return float(np.interp(v, o, s))


def loo_reff(tab: pd.DataFrame, temp, direction, soc_true, soc_hat, c_target, tau):
    """Reff(tau) interpolated in SOC from OTHER SOC groups at the same T/dir.

    One row per neighbouring SOC group: the one whose C-rate is closest to the
    target in log space, accepted only within 25 %. The pulse's own SOC group is
    removed entirely, so nothing from the replayed pulse or its siblings is used.
    """
    g = tab[(tab.T_nominal_C == temp) & (tab.direction == direction)
            & (tab.soc != soc_true)]
    nan = (np.nan, np.nan, "none", 0)
    if g.empty:
        return nan
    xs, ys, mis = [], [], []
    for soc, gg in g.groupby("soc"):
        k = (np.log(gg.c_rate.values / c_target) ** 2).argmin()
        row = gg.iloc[k]
        rel = abs(row.c_rate - c_target) / c_target
        if rel > 0.25:
            continue
        xs.append(float(soc)); ys.append(float(reff(row, tau))); mis.append(rel)
    if len(xs) < 2:
        return nan
    o = np.argsort(xs)
    xs, ys = np.array(xs)[o], np.array(ys)[o]
    # np.interp CLAMPS outside the neighbour range. At the lowest and highest
    # SOC group of a temperature the left-out point has no neighbour on one
    # side, so the "interpolation" is really a flat extrapolation - reported
    # separately rather than mixed into the interpolation error.
    mode = "interp" if xs[0] <= soc_hat <= xs[-1] else "extrap"
    return float(np.interp(soc_hat, xs, ys)), float(np.mean(mis)), mode, len(xs)


def validate(tab: pd.DataFrame, ocv: pd.DataFrame, pulses: dict) -> pd.DataFrame:
    out = []
    for _, r in tab.iterrows():
        temp = int(r.T_nominal_C)
        p = pulses[temp][r._rawkey]           # exact pulse this row was fitted on
        assert abs(p["I_med"] - r.I_A) < 5e-3
        soc_hat = soc_from_ocv(ocv, temp, p["V_pre"])
        rec = {"T_nominal_C": temp, "soc": r.soc, "direction": r.direction,
               "c_rate": r.c_rate, "I_A": r.I_A, "V_pre_V": p["V_pre"],
               "soc_hat": soc_hat, "soc_err": soc_hat - r.soc,
               "source_file": r.source_file, "fit_rmse_mV": r.fit_rmse_mV}
        for tau in EVAL_TAUS:
            te = min(tau, float(p["t_rel"][-1]))
            vm = float(np.interp(te, p["t_rel"], p["V"]))
            va = p["V_pre"] + p["I_med"] * reff(r, te)
            rl, mis, mode, nnb = loo_reff(tab, temp, r.direction, r.soc,
                                          soc_hat, r.c_rate, te)
            vl = p["V_pre"] + p["I_med"] * rl if np.isfinite(rl) else np.nan
            rec[f"t{int(tau)}_s_actual"] = round(te, 3)
            rec[f"V_meas_{int(tau)}s"] = round(vm, 5)
            rec[f"errA_{int(tau)}s_mV"] = round((va - vm) * 1000, 3)
            rec[f"errB_{int(tau)}s_mV"] = (round((vl - vm) * 1000, 3)
                                           if np.isfinite(vl) else np.nan)
            rec[f"loo_mode_{int(tau)}s"] = mode
            rec[f"loo_n_soc_{int(tau)}s"] = nnb
            rec[f"c_rate_mismatch_{int(tau)}s"] = (round(mis, 3)
                                                   if mis == mis else np.nan)
        rec["pulse_truncated"] = bool(p["dur_s"] < 9.5)
        rec["I_ripple"] = round(p["ripple"], 3)
        out.append(rec)
    return pd.DataFrame(out)


def ocv_cross_check(ocv: pd.DataFrame, temp: int = 25):
    """Independent check of the OCV table against the C/20 discharge sweep."""
    p = sorted(glob.glob(os.path.join(RAW, f"{temp}degC", "*C20DisCh*.mat")))
    if not p:
        return None
    r = load_meas_mat(p[0])
    t, V, I, Ah = r["t"], r["V"], r["I"], r["Ah"]
    m = I < -0.05                                   # the discharge half only
    if not m.any():
        return None
    i0 = int(np.flatnonzero(m)[0])
    soc = 1.0 + (Ah - Ah[i0]) / Q_RATED_AH
    keep = m & (soc > 0.02)
    s, v = soc[keep], V[keep]
    o = np.argsort(s)
    g = ocv[ocv.T_nominal_C == temp]
    pred = np.interp(g.soc.values, s[o], v[o])
    return pd.DataFrame({"soc": g.soc.values, "ocv_table_V": g.ocv_V.values,
                         "c20_dis_V": pred.round(5),
                         "diff_mV": ((g.ocv_V.values - pred) * 1000).round(1)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--dump-validation", default=None,
                    help="path for the per-pulse replay csv (outside outdir)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    src = pd.read_csv(args.src)
    pulses = {t: pulse_index(t) for t in TEMPS}
    cap1c = measured_1c_capacity()
    tab, ocv, dropped, snap = build(src, pulses, cap1c)

    tp = os.path.join(args.outdir, "samsung30t.csv")
    op = os.path.join(args.outdir, "samsung30t_ocv.csv")
    tab[COLS].to_csv(tp, index=False)
    ocv.to_csv(op, index=False)
    print(f"{tp}: {len(tab)} rows")
    print(f"{op}: {len(ocv)} rows")
    print(f"  SOC snapped by at most {snap:.5f}; {len(dropped)} duplicate "
          f"(T,soc,dir,c_rate) rows dropped (kept the longest rest)")
    print("  measured 1C capacity [Ah]: "
          + ", ".join(f"{t}degC {c:.3f}" for t, c in sorted(cap1c.items())))
    print(tab.groupby(["T_nominal_C", "direction"]).size().to_string())

    if args.no_validate:
        return
    v = validate(tab, ocv, pulses)
    print(f"\n--- replay of {len(v)} raw HPPC pulses ---")
    print(f"SOC recovered from the OCV table: median |err| "
          f"{v.soc_err.abs().median():.4f}, 95% {v.soc_err.abs().quantile(.95):.4f}")
    def stat(e, name):
        e = e.dropna()
        if not len(e):
            print(f"      {name:<34} n=0")
            return
        print(f"      {name:<34} n={len(e):>3}  median |e| {e.abs().median():7.2f} mV"
              f"   mean {e.mean():+7.2f}   95% {e.abs().quantile(.95):8.2f}"
              f"   max {e.abs().max():8.2f}")
    for tau in EVAL_TAUS:
        k = int(tau)
        print(f"  at {k} s:")
        stat(v[f"errA_{k}s_mV"], "A own row (all pulses)")
        m = v[f"loo_mode_{k}s"] == "interp"
        stat(v.loc[m, f"errB_{k}s_mV"], "B leave-one-SOC-out, interpolated")
        stat(v.loc[m & (v.soc >= 0.4), f"errB_{k}s_mV"],
             "B  ... restricted to SOC >= 0.4")
        stat(v.loc[m & (v.soc < 0.4), f"errB_{k}s_mV"],
             "B  ... SOC < 0.4 (convex R(SOC) knee)")
        stat(v.loc[v[f"loo_mode_{k}s"] == "extrap", f"errB_{k}s_mV"],
             "B  edge SOC (flat extrapolation)")
    sub = v[(v.soc == 0.5) & (v.direction == "discharge")]
    print("\n  named subset - every 50 % SOC discharge pulse, all six "
          "temperatures:")
    cols = ["T_nominal_C", "soc", "c_rate", "I_A", "V_pre_V", "V_meas_2s",
            "errA_2s_mV", "errB_2s_mV", "V_meas_10s", "errA_10s_mV",
            "errB_10s_mV"]
    print(sub[cols].to_string(index=False))
    if args.dump_validation:                 # kept OUT of the table directory,
        v.to_csv(args.dump_validation, index=False)   # which holds tables only
        print(f"per-pulse replay written to {args.dump_validation}")
    cc = ocv_cross_check(ocv, 25)
    if cc is not None:
        print("\nOCV table vs the 25 degC C/20 discharge sweep [mV]:")
        print(f"  median {cc.diff_mV.abs().median():.1f}, "
              f"max {cc.diff_mV.abs().max():.1f}")
    return v


if __name__ == "__main__":
    main()
