"""RPCWBY whole-life streams for the Mamba SOP diagnostic (V211/V213/V214 on the 15 SOP groups).

For each cell (Test#1, Test#2, Test#3-2024) every SOP-campaign member file of the V157 key tables is read in time order:
absolute time from Date_Time with the cache rule (forward wall-clock jumps are hidden gaps, per-piece median offset), cell
surface temperature = first Aux_Temperature column, same glitch cleaning and segment rule as build_cache_v211.
Per judged row (672) the stream indices of: the pulse's first sample (query = the sample before it), H0 (the recharge
start of its sweep, precheck/history_windows.csv) and the blackout start = the first sample of the earliest step of its
own search (any pass, seed included, pulse_owners keys). Nothing here reads the truth."""
import io, json, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import build_cache_v211 as B

HERE = Path(__file__).resolve().parent; OUT = HERE / 'cache'
KEYS = B.ROOT / 'experiments/same_search_exclusion_v157_20260921/keys'


def read_member(job):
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
    S = pd.read_csv(KEYS / 'raw_steps.csv', low_memory=False)
    jobs = [(c, m) for c in ('RPCWBY_TEST1', 'RPCWBY_TEST2', 'RPCWBY_TEST3') for m in sorted(S[S.cell == c].member.unique())]
    with ProcessPoolExecutor(10) as ex: parts = list(ex.map(read_member, jobs))
    W = pd.read_csv(HERE / 'precheck/history_windows.csv'); W = W[W.goal]
    K = pd.read_csv(KEYS / 'row_keys.csv').set_index('row_id')
    P = pd.read_csv(KEYS / 'pulse_owners.csv', low_memory=False); P = P[P.key.notna()]
    rows = []; meta = {}
    for cell in ('RPCWBY_TEST1', 'RPCWBY_TEST2', 'RPCWBY_TEST3'):
        ps = sorted([p for p in parts if p['cell'] == cell], key=lambda p: p['t'][0])
        for a, b in zip(ps[:-1], ps[1:]):
            cut = a['t'] >= b['t'][0]
            for k in ('t', 'V', 'I', 'T', 'hidden', 'row'): a[k] = a[k][~cut]
        t = np.concatenate([p['t'] for p in ps]); V = np.concatenate([p['V'] for p in ps]); I = np.concatenate([p['I'] for p in ps])
        T = np.concatenate([p['T'] for p in ps]); row = np.concatenate([p['row'] for p in ps])
        fid = np.concatenate([np.full(len(p['t']), k, np.int16) for k, p in enumerate(ps)])
        fb = (np.r_[False, np.diff(fid) != 0] & np.r_[False, np.diff(t) > B.GAP_S]) | np.concatenate([p['hidden'] for p in ps])
        assert (np.diff(t) > 0).all(), cell
        seg, nbrk = B.segments(t, I, fb)
        ok = (np.abs(I) <= 40.) & (V >= 2.40) & (V <= 4.30); T = np.where((T >= -30.) & (T <= 60.), T, np.nan).astype(np.float32)
        members = [p['member'] for p in ps]
        np.savez(OUT / f'rpcwby_stream_{cell}.npz', t=t, V=V, I=I, T=T, segment=seg, file_id=fid, file_row=row, ok=ok)
        pos = {(members[f], r): k for k, (f, r) in enumerate(zip(fid, row))}
        g = W[W.cell == cell]
        for r in g.itertuples():
            same = P[(P.member == r.member) & (P.key == K.at[r.row_id, 'search_key'])]
            first_same = int(same.first_row.min())
            q = pos.get((r.member, int(r.query_first_row))); h0 = pos.get((r.member, int(r.h0_row))); bo = pos.get((r.member, first_same))
            rows.append(dict(row_id=r.row_id, cell=cell, member=r.member, pulse_index=q, h0_index=h0, blackout_index=bo,
                             direction=r.direction, soc_point=r.soc_point))
        meta[cell] = dict(files=len(ps), samples=int(len(t)), days=float((t[-1] - t[0]) / 86400), segments=int(seg[-1] + 1), breaks=nbrk,
                          set_back=int(sum(p['set_back'] for p in ps)), replayed=int(sum(p['replayed'] for p in ps)), glitches=int((~ok).sum()))
    R = pd.DataFrame(rows); R.to_csv(OUT / 'rpcwby_stream_rows.csv', index=False)
    meta['rows'] = int(len(R)); meta['rows_missing_index'] = int(R[['pulse_index', 'h0_index', 'blackout_index']].isna().any(axis=1).sum())
    meta['blackout_before_h0'] = int((R.blackout_index < R.h0_index).sum())
    json.dump(meta, open(OUT / 'rpcwby_stream_summary.json', 'w'), indent=1); print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
