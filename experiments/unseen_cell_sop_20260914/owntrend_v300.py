"""V300 (PROTOCOL_OWNTREND_V300.md): a centre from the cell's own observations. OT (no learning): R = prevR exp(ext),
ext = log(prevR / prev2R) clip((Ah_q - prev_Ah) / (prev_Ah - prev2_Ah), 0, 3) (local_sop2.features), ext = 0 without prev2;
I = H / R, P = Vlim I (current cap as local_sop.predict). Centre: in-domain rows log median of DN6, G1, OT; out-of-domain rows
(V298 rule) OT alone; no member -> the V298 centre. Applied to the three-cell LOCO, third-cell-only and S5 fold centres.
Gates: G1 / G2 = appdomain_v298 rule off / on reproduce L and V298.
usage: python owntrend_v300.py   (torch_env; after owntrend_v300/v300_prereg.sha256)"""
import hashlib
import json
import warnings

import numpy as np, pandas as pd
from run_envelope import HERE, dump
import compare_v278 as CV, invariance_v276 as I6, closedloop_v255 as V5, closedloop_v251 as C1
import s5_v286 as S6
import adaptive_v284 as A4
import strictfull_v273 as S
import leakfree_v272 as V2
import appdomain_v298 as AP

warnings.simplefilter('ignore')
OUT = HERE / 'owntrend_v300'; S6.OUT = OUT; AP.OUT = OUT; CV.TMP = OUT / 'tmp'
NAMES = V2.NAMES; GK = C1.GK; MEMBERS = ('DN6', 'G1', 'OT'); TOL = 1e-12
LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s); AP.LOG.append(s)


def check_hashes():
    bad = []
    for line in (OUT / 'v300_prereg.sha256').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            h, p = line.split(None, 1); q = HERE / p.strip()
            if not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest() != h:
                bad.append(p.strip())
    if bad:
        raise SystemExit(f'registration mismatch: {bad}')


def ot_pred(X):
    h10 = (X.horizon_s >= 5).to_numpy()
    RA = X.prevR.to_numpy(float); p2R = np.where(h10, X.prev2_R10, X.prev2_R2).astype(float)
    with np.errstate(all='ignore'):
        obs = np.log(RA / p2R); dah = (X.Ah_q - X.prev_Ah).to_numpy(float) / (X.prev_Ah - X.prev2_Ah).to_numpy(float)
        ext = np.where(np.isfinite(obs) & np.isfinite(dah), obs * np.clip(dah, 0.0, 3.0), 0.0)
        R = RA * np.exp(ext); H = X.H.to_numpy(float); vl = X.Vlim.to_numpy(float); imax = X.Imax.to_numpy(float); vpre = X.V_pre.to_numpy(float)
        chg = (X.direction == 'charge').to_numpy(); I = H / R
        vend = np.where(chg, vpre + imax * R, vpre - imax * R)
        P = np.where(I > imax, imax * vend, vl * I); P = np.where(H <= 0, 0.0, P); P = np.where(np.isfinite(RA) & (RA > 0), P, np.nan)
    return pd.Series(P, index=X.row_id.to_numpy()), pd.Series(ext, index=X.row_id.to_numpy())


def combine(frames, key, ot, ood, fallback):
    """frames: {name: frame with key + row_id + pred_power_W}; the new centre per (key, row)"""
    W = None
    for n in ('DN6', 'G1'):
        f = frames[n][[key, 'row_id', 'pred_power_W']].rename(columns={'pred_power_W': n})
        W = f if W is None else W.merge(f, on=[key, 'row_id'], how='outer')
    W['OT'] = W.row_id.map(ot)
    oo = W.row_id.isin(ood).to_numpy()
    with np.errstate(all='ignore'):
        L = np.log(W[list(MEMBERS)].to_numpy(float)); L[~np.isfinite(L)] = np.nan
        L[oo, :2] = np.nan                                              # out of domain: OT alone
        W['m'] = np.nanmedian(L, axis=1)
    W['n_members'] = np.isfinite(L).sum(1)
    fb = fallback.set_index([key, 'row_id']).m
    miss = ~np.isfinite(W.m.to_numpy())
    W.loc[miss, 'm'] = fb.reindex(pd.MultiIndex.from_frame(W.loc[miss, [key, 'row_id']])).to_numpy()
    W['fallback'] = miss
    return W


def three_cells(D, Bm, J, groups_all, ood, ot):
    TH = V2.boundaries(D, 'min_error')
    Fv = {n: V2.loco(D, n, TH) for n in NAMES}; Sv = pd.concat([V2.strict(D, n, TH) for n in NAMES], ignore_index=True)
    Cfb = AP.gated_centres(Fv, ood, AP.GATED); Sfb = AP.gated_strict(Sv, ood, AP.GATED)
    Cv = combine(Fv, 'fold', ot, ood, Cfb)
    Sframes = {n: Sv[Sv.name == n][['train_cell', 'row_id', 'pred_power_W']] for n in ('DN6', 'G1')}
    Sc = combine(Sframes, 'train_cell', ot, ood, Sfb)
    X = dict(D=D, TH=TH, Fv=Fv, C=Cv, Sc=Sc, Bc=S.set_centres(Bm, Cv, 'V300'), sm=Sc.set_index(['train_cell', 'row_id']).m)
    b0, s0 = CV.arm_B0(X, 0.05, groups_all)
    fold = {(f, r): float(np.exp(m)) for f, r, m in zip(Cv.fold, Cv.row_id, Cv.m)}
    cen = np.array([fold[(c, r)] for c, r in zip(J.evaluation_group, J.row_id)])
    ad, _, _ = A4.adapt(J.assign(central=cen), s0, A4.GAMMA, A4.TAU, 'cell')
    fix = b0.reindex(J.row_id).to_numpy(); sf, Gf = A4.score(J, fix); sa, Ga = A4.score(J, ad)
    return dict(Cv=Cv, s0=s0, FIX=sf, AD=sa, G_ad=Ga, cen=cen)


def build_S5(D, X5, ood, ot):
    Dall = S6.combine(D, X5); TH5 = V2.learn(Dall[Dall.evaluation_group != 'S5'], 'min_error')
    Dr = Dall.copy(); Dr['region'] = V2.assign(Dr, TH5)
    F = {n: (lambda f: f[f.fold == 'S5'].reset_index(drop=True))(V2.folds(n, Dr)) for n in NAMES}
    fb = AP.gated_centres(F, ood, AP.GATED)
    return combine(F, 'fold', ot, ood, fb)


def main():
    OUT.mkdir(exist_ok=True); check_hashes(); say('registration: ok')
    Bm = V5.load(); groups_all = Bm[GK].drop_duplicates().sort_values(GK).reset_index(drop=True)
    D = CV.table_from('base', *I6.sources()); J = S6.bench_J(Bm)
    S6.XD = HERE / 'anchorfix_v297' / 'out_final'; X5 = S6.s5_rows((2, 10))
    ood3, _ = AP.ood_rows(D); ood5, _ = AP.ood_rows(X5); ood = ood3 | ood5
    res = dict(protocol='PROTOCOL_OWNTREND_V300.md')
    # gates with the V298 code
    T0 = AP.three_cells(D, Bm, J, groups_all, ood, ())
    T8 = AP.three_cells(D, Bm, J, groups_all, ood, AP.GATED)
    Gs = []; C58 = AP.build_S5(D, X5, ood, AP.GATED); r8 = {}
    AP.part_S5('S5_V298', C58, X5, Bm, T8['Cv'], r8, Gs)
    ref8 = json.load(open(HERE / 'appdomain_v298/summary.json'))
    g = dict(G1=bool(T0['FIX']['closed_loop'] == 9 and T0['AD']['closed_loop'] == 13),
             G2=bool(T8['FIX']['closed_loop'] == ref8['three_cells']['FIX']['closed_loop'] and T8['AD']['closed_loop'] == ref8['three_cells']['AD']['closed_loop']
                     and r8['S5_V298']['C0']['all']['passed'] == ref8['S5_ruleon']['C0']['all']['passed'] and AP.same(ref8['S5_ruleon']['C0'], r8['S5_V298']['C0'])))
    res['gates'] = g; say('gates:', g)
    if not all(g.values()):
        dump(OUT / 'summary.json', V2.clean(res)); raise SystemExit('a gate failed')
    # OT alone (descriptive)
    ot3, ext3 = ot_pred(D); ot5, ext5 = ot_pred(X5)
    for nm, X, ot in (('three_cells', D, ot3), ('S5', X5, ot5)):
        Y = X.assign(r=np.log(ot.reindex(X.row_id).to_numpy() / X.truth_power_W.to_numpy()))
        res[f'OT_alone_{nm}'] = {f'{a} {b} {c:g}': dict(n=int(np.isfinite(gg.r).sum()), median=float(gg.r.median()))
                                 for (a, b, c), gg in Y.groupby(['evaluation_group', 'direction', 'temp_C'])}
    # the new centre
    T1 = three_cells(D, Bm, J, groups_all, ood, ot3)
    res['three_cells'] = dict(FIX=T1['FIX'], AD=T1['AD'], s0=T1['s0'], V298=dict(FIX=T8['FIX']['closed_loop'], AD=T8['AD']['closed_loop']),
                              members=T1['Cv'][T1['Cv'].fold == T1['Cv'].row_id.map(D.set_index('row_id').evaluation_group)].n_members.value_counts().to_dict())
    say('three cells (V300): FIX', T1['FIX']['closed_loop'], 'AD', T1['AD']['closed_loop'], '| V298: FIX', T8['FIX']['closed_loop'], 'AD', T8['AD']['closed_loop'], '| scales', T1['s0'])
    C5 = build_S5(D, X5, ood, ot5)
    AP.part_S5('S5_V300', C5, X5, Bm, T1['Cv'], res, Gs)
    res['S5_V298'] = r8['S5_V298']
    pd.concat(Gs, ignore_index=True).to_csv(OUT / 'groups_S5.csv', index=False)
    p = res['S5_V300']['C0']['all']['passed']; ad3 = T1['AD']['closed_loop']
    res['verdict'] = '개선' if p >= 8 else ('부분' if p >= 5 else '효과 없음')
    res['guard_three_cells'] = '세 셀을 해침' if ad3 <= 11 else 'ok'
    for nm in ('S5_V298', 'S5_V300'):
        R = pd.read_csv(OUT / f'S5_rows_{nm}.csv'); R['r'] = np.log(R.central / R.truth)
        res[nm]['condition_medians'] = {f'{a} {b} {c} {d:g}': float(v) for (a, b, c, d), v in R.groupby(['set', 'direction', 'temp_C', 'horizon_s']).r.median().items()}
        res[nm]['C0_scale'] = {g_: dict(first=float(x.scale_C0.iloc[0]), last=float(x.scale_C0.iloc[-1]), min=float(x.scale_C0.min())) for g_, x in R.groupby('evaluation_group')}
    say('verdict (S5 C0 all):', p, '/', res['S5_V300']['C0']['all']['eligible'], '->', res['verdict'], '| guard:', res['guard_three_cells'], '(three-cell AD', ad3, ')')
    say('C0 scale V298:', res['S5_V298']['C0_scale'], '| V300:', res['S5_V300']['C0_scale'])
    dump(OUT / 'summary.json', V2.clean(res)); (OUT / 'run.log').write_text('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
