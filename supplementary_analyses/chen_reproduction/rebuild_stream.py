"""Rebuild the deleted Chen-reproduction input streams (mamba_v211/cache/rpcwby_stream_*.npz and rpcwby_stream_rows.csv).

The original builder (build_rpcwby_stream_v211.py) took its member list from V157 keys/raw_steps.csv and the row positions
from precheck/history_windows.csv, row_keys.csv and pulse_owners.csv; raw_steps, row_keys and pulse_owners are gone.
Here the reading, clock, glitch and segment rules are the original ones (same functions), the member list is tried from
history_windows.csv (all 1916 rows), and the stream indices of every benchmark row are taken from bench_rows.csv, which
stored the original pulse_index, h0_index and blackout_index. The rebuild is accepted only if, for all 672 rows, the
rebuilt stream at the stored pulse_index and h0_index points to the same member and raw row as history_windows.csv.
usage: python rebuild_stream.py [members_file]   (cwd = this folder; writes ./cache)"""
import io
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

X = Path(__file__).resolve().parents[2] / "experiments/unseen_cell_sop_20260914"
sys.path.insert(0, str(X / "mamba_v211"))
import numpy as np
import pandas as pd
import build_cache_v211 as B

OUT = Path(__file__).resolve().parent / "cache"; OUT.mkdir(exist_ok=True)
CELLS = ("RPCWBY_TEST1", "RPCWBY_TEST2", "RPCWBY_TEST3")


def read_member(job):                       # verbatim from build_rpcwby_stream_v211.read_member
    cell, member = job
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(B.RPC[cell]).read(member)), low_memory=False)
    d.columns = [c.replace('﻿', '').strip() for c in d.columns]
    aux = [c for c in d.columns if c.startswith('Aux_Temperature')]
    tt = d['Test_Time(s)'].to_numpy(float); V = d['Voltage(V)'].to_numpy(float); I = d['Current(A)'].to_numpy(float)
    T = d[aux[0]].to_numpy(float) if aux else np.full(len(d), np.nan)
    w = (pd.to_datetime(d['Date_Time'], format='mixed') - pd.Timestamp('1970-01-01')).dt.total_seconds().to_numpy()
    row = np.arange(len(d))
    ok = np.isfinite(tt) & np.isfinite(V) & np.isfinite(I) & np.isfinite(w)
    tt, V, I, T, w, row = tt[ok], V[ok], I[ok], T[ok], w[ok], row[ok]
    keep = np.r_[True, np.diff(tt) > 0]; tt, V, I, T, w, row = tt[keep], V[keep], I[keep], T[keep], w[keep], row[keep]
    minute = bool(np.all(np.mod(w, 60.) == 0.))
    ta, hidden, back = B.wall_time(tt, w, 120. if minute else 30.)
    mono = np.r_[True, ta[1:] > np.maximum.accumulate(ta)[:-1]]
    return dict(cell=cell, member=member, t=ta[mono], V=V[mono].astype(np.float32), I=I[mono].astype(np.float32), T=T[mono].astype(np.float32),
                hidden=hidden[mono], row=row[mono], set_back=back, replayed=int((~mono).sum()))


def main():
    W = pd.read_csv(X / "mamba_v211/precheck/history_windows.csv")
    Bn = pd.read_csv(X / "closedloop_v251/src/bench_rows.csv")
    if len(sys.argv) > 1:
        M = pd.read_csv(sys.argv[1])          # columns cell, member
    else:
        M = W[["cell", "member"]].drop_duplicates()
    jobs = [(c, m) for c in CELLS for m in sorted(M[M.cell == c].member.unique())]
    with ProcessPoolExecutor(10) as ex:
        parts = list(ex.map(read_member, jobs))
    G = W[W.goal].set_index("row_id")
    rows, meta, bad = [], {}, []
    for cell in CELLS:
        ps = sorted([p for p in parts if p['cell'] == cell], key=lambda p: p['t'][0])
        for a, b in zip(ps[:-1], ps[1:]):
            cut = a['t'] >= b['t'][0]
            for k in ('t', 'V', 'I', 'T', 'hidden', 'row'):
                a[k] = a[k][~cut]
        t = np.concatenate([p['t'] for p in ps]); V = np.concatenate([p['V'] for p in ps]); I = np.concatenate([p['I'] for p in ps])
        T = np.concatenate([p['T'] for p in ps]); row = np.concatenate([p['row'] for p in ps])
        fid = np.concatenate([np.full(len(p['t']), k, np.int16) for k, p in enumerate(ps)])
        fb = (np.r_[False, np.diff(fid) != 0] & np.r_[False, np.diff(t) > B.GAP_S]) | np.concatenate([p['hidden'] for p in ps])
        assert (np.diff(t) > 0).all(), cell
        seg, nbrk = B.segments(t, I, fb)
        ok = (np.abs(I) <= 40.) & (V >= 2.40) & (V <= 4.30); T = np.where((T >= -30.) & (T <= 60.), T, np.nan).astype(np.float32)
        members = np.array([p['member'] for p in ps])
        np.savez(OUT / f'rpcwby_stream_{cell}.npz', t=t, V=V, I=I, T=T, segment=seg, file_id=fid, file_row=row, ok=ok)
        n = len(t)
        for r in Bn[Bn.cell == cell].itertuples():
            g = G.loc[r.row_id]
            chk = {}
            for name, idx, want in (("pulse", r.pulse_index, int(g.query_first_row)), ("h0", r.h0_index, int(g.h0_row))):
                idx = int(idx)
                chk[name] = idx < n and members[fid[idx]] == g.member and int(row[idx]) == want
            if not all(chk.values()):
                bad.append(dict(row_id=r.row_id, cell=cell, member=g.member, pulse_index=int(r.pulse_index), want_row=int(g.query_first_row),
                                got_member=members[fid[int(r.pulse_index)]] if int(r.pulse_index) < n else None,
                                got_row=int(row[int(r.pulse_index)]) if int(r.pulse_index) < n else None, **chk))
            rows.append(dict(row_id=r.row_id, cell=cell, member=r.member, pulse_index=int(r.pulse_index), h0_index=int(r.h0_index),
                             blackout_index=int(r.blackout_index), direction=r.direction, soc_point=r.soc_point))
        meta[cell] = dict(files=len(ps), samples=int(n), days=float((t[-1] - t[0]) / 86400), segments=int(seg[-1] + 1), breaks=int(nbrk),
                          glitches=int((~ok).sum()))
    pd.DataFrame(rows).to_csv(OUT / 'rpcwby_stream_rows.csv', index=False)
    meta["rows"] = len(rows); meta["rows_failing_index_check"] = len(bad)
    pd.DataFrame(bad).to_csv(OUT / "index_check_failures.csv", index=False)
    json.dump(meta, open(OUT / 'rpcwby_stream_summary.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))
    if bad:
        print(pd.DataFrame(bad).head(10).to_string())


if __name__ == '__main__':
    main()
