"""V298 (PROTOCOL_APPDOMAIN_V298.md): predictor-level applicability domain. A row whose preceding-load relation (sign of
I_off against the query direction) differs from the training configuration of its direction (charge: opposite, discharge:
same) is outside the domain; there the centre is the log median of prev and L4 only (M6, DN6, G1 carry off-basis rules
fitted on the training configuration); if neither is available, the five-predictor centre. Applied to every centre
(three-cell LOCO, third-cell-only strict, S5 fold). Calibration (V273 / V286) and adaptation (V284) unchanged.
Gates: G1 rule off reproduces the registered L FIX / AD requests; G2 rule off reproduces V297 arm B97.
usage: python appdomain_v298.py   (torch_env; after appdomain_v298/v298_prereg.sha256)"""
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

warnings.simplefilter('ignore')
OUT = HERE / 'appdomain_v298'; S6.OUT = OUT; CV.TMP = OUT / 'tmp'
NAMES = V2.NAMES; CELLS = V5.CELLS; GK = C1.GK; GATED = ('M6', 'DN6', 'G1'); TOL = 1e-12
TRAIN_REL = {'charge': 'opposite', 'discharge': 'same'}
LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def check_hashes():
    bad = []
    for line in (OUT / 'v298_prereg.sha256').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            h, p = line.split(None, 1); q = HERE / p.strip()
            if not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest() != h:
                bad.append(p.strip())
    if bad:
        raise SystemExit(f'registration mismatch: {bad}')


def ood_rows(X):
    I = X.I_off.to_numpy(float); same = np.where(X.direction == 'charge', I > 0, I < 0)
    rel = np.where(np.isfinite(I), np.where(same, 'same', 'opposite'), 'unknown')
    ood = (rel != 'unknown') & (rel != X.direction.map(TRAIN_REL).to_numpy())
    return set(X.row_id[ood]), pd.Series(rel, index=X.row_id.to_numpy())


def gated_centres(Fs, ood, gated):
    """V2.centres with the gated predictors removed on out-of-domain rows; fallback to the five where none is left"""
    Cu = V2.centres(Fs)
    if not gated:
        return Cu
    G = {n: (f.assign(pred_power_W=np.where(f.row_id.isin(ood), np.nan, f.pred_power_W)) if n in gated else f) for n, f in Fs.items()}
    Cg = V2.centres(G)
    m = Cg.merge(Cu[['fold', 'row_id', 'm']].rename(columns={'m': 'm_all'}), on=['fold', 'row_id'], how='left')
    m['m'] = np.where(np.isfinite(m.m), m.m, m.m_all)
    return m.drop(columns='m_all')


def gated_strict(Sv, ood, gated):
    Su = S.light_strict_centres(Sv)
    if not gated:
        return Su
    Sg = S.light_strict_centres(Sv.assign(pred_power_W=np.where(Sv.name.isin(gated) & Sv.row_id.isin(ood), np.nan, Sv.pred_power_W)))
    m = Sg.merge(Su[['train_cell', 'row_id', 'm']].rename(columns={'m': 'm_all'}), on=['train_cell', 'row_id'], how='left')
    m['m'] = np.where(np.isfinite(m.m), m.m, m.m_all)
    return m.drop(columns='m_all')


def three_cells(D, Bm, J, groups_all, ood, gated):
    TH = V2.boundaries(D, 'min_error')
    Fv = {n: V2.loco(D, n, TH) for n in NAMES}; Sv = pd.concat([V2.strict(D, n, TH) for n in NAMES], ignore_index=True)
    Cv = gated_centres(Fv, ood, gated); Sc = gated_strict(Sv, ood, gated)
    X = dict(D=D, TH=TH, Fv=Fv, C=Cv, Sc=Sc, Bc=S.set_centres(Bm, Cv, 'V298'), sm=Sc.set_index(['train_cell', 'row_id']).m)
    b0, s0 = CV.arm_B0(X, 0.05, groups_all)
    fold = {(f, r): float(np.exp(m)) for f, r, m in zip(Cv.fold, Cv.row_id, Cv.m)}
    cen = np.array([fold[(c, r)] for c, r in zip(J.evaluation_group, J.row_id)])
    ad, _, _ = A4.adapt(J.assign(central=cen), s0, A4.GAMMA, A4.TAU, 'cell')
    fix = b0.reindex(J.row_id).to_numpy()
    sf, Gf = A4.score(J, fix); sa, Ga = A4.score(J, ad)
    return dict(X=X, Cv=Cv, fix=fix, ad=ad, s0=s0, FIX=sf, AD=sa, G_fix=Gf, G_ad=Ga, cen=cen)


def build_S5(D, X5, ood, gated):
    Dall = S6.combine(D, X5); TH5 = V2.learn(Dall[Dall.evaluation_group != 'S5'], 'min_error')
    Dr = Dall.copy(); Dr['region'] = V2.assign(Dr, TH5)
    F = {n: (lambda f: f[f.fold == 'S5'].reset_index(drop=True))(V2.folds(n, Dr)) for n in NAMES}
    return gated_centres(F, ood, gated)


def part_S5(name, C5, X5, Bm, C_loco, res, Gs):
    """s5_v286.part_B after its build_B call, with the given fold-S5 centres"""
    s0, cal = S6.s0_S5(C5, C_loco, Bm); J = S6.S5_J(X5, C5)
    assert np.isfinite(J.central).all()
    res[name] = dict(s0=cal, open_loop={f'{st} {d}': S6.stats(g) for (st, d), g in J.groupby(['set', 'direction'])}, open_loop_all=S6.stats(J))
    out = J.copy()
    for pol, unit in (('FIX', None), ('C0', 'cell'), ('C1', 'dir')):
        if unit is None:
            req = s0 * J.central.to_numpy(); sc = np.full(len(J), s0); ev = req / J.truth.to_numpy() > 1 + 1e-9
        else:
            req, sc, ev = S6.adapt1(J, s0, A4.GAMMA, A4.TAU, unit)
        sm, G = S6.score_S5(J, req); res[name][pol] = sm
        res[name][pol]['failed_groups'] = [f'{x.set} {x.direction} {x.temp_C} C {x.horizon_s:g} s (n {x.n}, u {x.util_q50:.3f}, it {x.int_rate:.3f})'
                                           for x in G[G.eligible & ~G.passed].itertuples()]
        Gs.append(G.assign(arm=name, policy=pol)); out[f'req_{pol}'] = req; out[f'scale_{pol}'] = sc; out[f'clamp_{pol}'] = ev
        say(f"{name} {pol}: main {sm['main']['passed']}/{sm['main']['eligible']}  secondary {sm['secondary']['passed']}/{sm['secondary']['eligible']}  "
            f"all {sm['all']['passed']}/{sm['all']['eligible']}  int {100 * sm['int_rate']:.2f} %  util {100 * sm['util_q50']:.1f} %  exceed {sm['exceed_rows']}")
    up = []
    for s in V5.GRID:
        sm, _ = S6.score_S5(J, s * J.central.to_numpy()); up.append((sm['main']['passed'], sm['all']['passed'], float(s)))
    res[name]['oracle_fixed_scale_posthoc'] = dict(main_max=int(max(u[0] for u in up)), all_max=int(max(u[1] for u in up)),
                                                   scales_main_max=[u[2] for u in up if u[0] == max(x[0] for x in up)])
    out.sort_values('tkey').to_csv(OUT / f'S5_rows_{name}.csv', index=False, float_format='%.10g')
    return J


def same(a, b):
    if isinstance(a, dict):
        return all(same(a[k], b.get(k)) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= TOL
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    OUT.mkdir(exist_ok=True); check_hashes(); say('registration: ok')
    Bm = V5.load(); groups_all = Bm[GK].drop_duplicates().sort_values(GK).reset_index(drop=True)
    D = CV.table_from('base', *I6.sources()); J = S6.bench_J(Bm)
    S6.XD = HERE / 'anchorfix_v297' / 'out_final'; X5 = S6.s5_rows((2, 10))
    ood3, rel3 = ood_rows(D); ood5, rel5 = ood_rows(X5); ood = ood3 | ood5
    res = dict(protocol='PROTOCOL_APPDOMAIN_V298.md', ood_rows=dict(three_cells=len(ood3), S5=len(ood5),
               three_cells_by=pd.crosstab(D.direction, rel3.reindex(D.row_id).to_numpy()).to_dict(), S5_by=pd.crosstab(X5.direction, rel5.reindex(X5.row_id).to_numpy()).to_dict()))
    say('out-of-domain rows:', res['ood_rows'])
    # G1: rule off reproduces the registered three-cell L
    T0 = three_cells(D, Bm, J, groups_all, ood, ())
    ref_b0 = pd.read_csv(HERE / 'compare_v278/L/requests_B0.csv', float_precision='round_trip').set_index('row_id').pred.reindex(J.row_id).to_numpy()
    ref_ad = pd.read_csv(HERE / 'adaptive_v284/requests_AD.csv', float_precision='round_trip').set_index('row_id').request.reindex(J.row_id).to_numpy()
    g1 = dict(fix_max_rel=float(np.max(np.abs(T0['fix'] / ref_b0 - 1))), ad_max_rel=float(np.max(np.abs(T0['ad'] / ref_ad - 1))), fix=T0['FIX']['closed_loop'], ad=T0['AD']['closed_loop'])
    g1['ok'] = bool(g1['fix_max_rel'] <= TOL and g1['ad_max_rel'] <= TOL); res['G1'] = g1; say('G1:', g1)
    # G2: rule off reproduces V297 B97
    Gs = []; C5u = build_S5(D, X5, ood, ())
    part_S5('S5_ruleoff', C5u, X5, Bm, T0['Cv'], res, Gs)
    ref97 = json.load(open(HERE / 'anchorfix_v297/summary.json'))['B97']
    g2 = {k: same(ref97[k], res['S5_ruleoff'][k]) for k in ('s0', 'FIX', 'C0', 'C1', 'oracle_fixed_scale_posthoc')}
    res['G2'] = dict(per_key=g2, ok=bool(all(g2.values()))); say('G2:', res['G2'])
    if not (g1['ok'] and res['G2']['ok']):
        dump(OUT / 'summary.json', V2.clean(res)); (OUT / 'run.log').write_text('\n'.join(LOG) + '\n'); raise SystemExit('a gate failed')
    # main: rule on
    T1 = three_cells(D, Bm, J, groups_all, ood, GATED)
    res['three_cells'] = dict(FIX=T1['FIX'], AD=T1['AD'], s0=T1['s0'], ruleoff=dict(FIX=T0['FIX']['closed_loop'], AD=T0['AD']['closed_loop']))
    say('three cells (rule on): FIX', T1['FIX']['closed_loop'], 'AD', T1['AD']['closed_loop'], '| rule off: FIX', T0['FIX']['closed_loop'], 'AD', T0['AD']['closed_loop'], '| scales', T1['s0'])
    C5g = build_S5(D, X5, ood, GATED)
    part_S5('S5_ruleon', C5g, X5, Bm, T1['Cv'], res, Gs)
    pd.concat(Gs, ignore_index=True).to_csv(OUT / 'groups_S5.csv', index=False)
    p = res['S5_ruleon']['C0']['all']['passed']; ad3 = T1['AD']['closed_loop']
    res['verdict'] = '개선' if p >= 5 else ('부분' if p >= 2 else '효과 없음')
    res['guard_three_cells'] = '세 셀을 해침' if ad3 <= 11 else 'ok'
    for nm in ('S5_ruleoff', 'S5_ruleon'):
        R = pd.read_csv(OUT / f'S5_rows_{nm}.csv'); R['r'] = np.log(R.central / R.truth)
        res[nm]['condition_medians'] = {f'{a} {b} {c} {d:g}': float(v) for (a, b, c, d), v in R.groupby(['set', 'direction', 'temp_C', 'horizon_s']).r.median().items()}
        res[nm]['C0_scale'] = {g: dict(first=float(x.scale_C0.iloc[0]), last=float(x.scale_C0.iloc[-1]), min=float(x.scale_C0.min())) for g, x in R.groupby('evaluation_group')}
    say('verdict (S5 C0 all):', p, '/', res['S5_ruleon']['C0']['all']['eligible'], '->', res['verdict'], '| guard:', res['guard_three_cells'], '(three-cell AD', ad3, ')')
    say('C0 scale rule off:', res['S5_ruleoff']['C0_scale'], '| rule on:', res['S5_ruleon']['C0_scale'])
    dump(OUT / 'summary.json', V2.clean(res)); (OUT / 'run.log').write_text('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
