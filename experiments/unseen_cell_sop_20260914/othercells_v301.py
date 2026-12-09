"""V301 (PROTOCOL_OTHERCELLS_V301.md): frozen L vs frozen V300 on cells not used to choose V300 (P6, P7: Panasonic NCA;
L4: LFP), anchors = the previous segment's truth pulse (othercells_v301/out_final). Both configurations fitted on the three
Samsung cells only (new rows = one fold labelled 'S5' for the existing helpers), V_pre region boundaries, one scale by the
V286 rule from each configuration's own centres. FIX at tau 4 / 5 / 6 %, C0 per cell (V284 ACI, order = file name, row).
Gate G2: the same scorer on S5 (V297 features) reproduces V297 B97 (L) and V300 (V300).
usage: python othercells_v301.py   (torch_env; after othercells_v301/v301_prereg.sha256)"""
import hashlib
import json
import warnings

import numpy as np, pandas as pd
from run_envelope import HERE, dump
import compare_v278 as CV, invariance_v276 as I6, closedloop_v255 as V5, closedloop_v251 as C1
import s5_v286 as S6
import adaptive_v284 as A4
import leakfree_v272 as V2
import appdomain_v298 as AP
import owntrend_v300 as OT

warnings.simplefilter('ignore')
OUT = HERE / 'othercells_v301'; S6.OUT = OUT; AP.OUT = OUT; OT.OUT = OUT; CV.TMP = OUT / 'tmp'
GK = C1.GK; CELLS_NEW = ('P6', 'P7', 'L4'); MIN_GROUP = 3; LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def check_hashes():
    bad = []
    for line in (OUT / 'v301_prereg.sha256').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            h, p = line.split(None, 1); q = HERE / p.strip()
            if not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest() != h:
                bad.append(p.strip())
    if bad:
        raise SystemExit(f'registration mismatch: {bad}')


def load_new(folder):
    parts = []
    for c in CELLS_NEW:
        R = pd.read_csv(folder / f'rows_{c}.csv'); F = pd.read_csv(folder / f'feats_{c}.csv')
        X = R.merge(F, on='row_id', how='left'); X['R10_q'] = X.R10_final; X['R2_q'] = np.nan; X['R1_q'] = np.nan
        parts.append(X)
    X = pd.concat(parts, ignore_index=True)
    vl = X.voltage_limited.astype(bool); has = X.note.isna() if 'note' in X else pd.Series(True, index=X.index); load_ok = X.off_dur_s >= 5.0
    X['set'] = np.select([vl & has & load_ok & (X.rest_s >= 60.0), vl & has & load_ok & (X.rest_s < 60.0)], ['main', 'secondary'], 'out')
    X = X[X.set != 'out'].copy()
    X['tkey'] = X.groupby('cell').member.rank(method='dense') * 1e7 + X.q_row
    X['evaluation_group'] = 'S5'                                        # one fold: fitted on the three Samsung cells only
    return S6.derive(X).reset_index(drop=True)


def cal_scale(C5, C_loco, Bm, tau):
    """s5_v286.s0_S5 at a given tau"""
    cen5 = C5.set_index('row_id').m; loco = {(f, r): m for f, r, m in zip(C_loco.fold, C_loco.row_id, C_loco.m)}
    p = np.array([np.exp(loco.get((g, r), np.nan)) if d == 'discharge' else np.exp(cen5.get(r, np.nan)) for r, g, d in zip(Bm.row_id, Bm.evaluation_group, Bm.direction)], float)
    t = Bm.truth.to_numpy(); ok = np.isfinite(p)
    return V5.choose(p[ok], t[ok], tau)[0]


def score(X, C5, s0, tag):
    cen = np.exp(C5[C5.fold == 'S5'].set_index('row_id').m.reindex(X.row_id).to_numpy())
    J = X[['row_id', 'cell', 'set', 'direction', 'temp_C', 'horizon_s', 'tkey']].assign(truth=X.truth_power_W.to_numpy(), central=cen)
    J['evaluation_group'] = J.cell + '|' + J.set
    assert np.isfinite(J.central).all(), (tag, int((~np.isfinite(J.central)).sum()))
    out = {}
    for pol in ('FIX', 'C0'):
        if pol == 'FIX':
            req = s0 * J.central.to_numpy()
        else:
            req = np.full(len(J), np.nan)
            for c, g in J.groupby('cell'):
                r_, _, _ = S6.adapt1(g, s0, A4.GAMMA, A4.TAU, 'cell'); req[J.index.get_indexer(g.index)] = r_
        summ, G = C1.closed_loop(J, req)
        G['eligible'] = G.n >= MIN_GROUP; G['passed'] = (G.util_q50 >= 0.80) & (G.int_rate <= 0.10)
        G['cell'] = G.evaluation_group.str.split('|').str[0]; G['set'] = G.evaluation_group.str.split('|').str[1]
        e = G[G.eligible]
        tal = {f'{c} {st}': [int(g.passed.sum()), int(len(g))] for (c, st), g in e.groupby(['cell', 'set'])}
        oth = e[e.cell.isin(CELLS_NEW)]
        out[pol] = dict(tally=tal, other_main=[int(oth[oth.set == 'main'].passed.sum()), int((oth.set == 'main').sum())],
                        other_secondary=[int(oth[oth.set == 'secondary'].passed.sum()), int((oth.set == 'secondary').sum())],
                        all_passed=int(e.passed.sum()), all_eligible=int(len(e)), int_rate=summ['int_rate'], util_q50=summ['util_q50'],
                        depth_max=summ['depth_max'], depth_q95=summ['depth_q95'])
        G.assign(config=tag, policy=pol).to_csv(OUT / f'groups_{tag}_{pol}.csv', index=False)
    r = np.log(J.central / J.truth)
    out['open_loop'] = {f'{c} {st} {d}': dict(n=int(len(g)), q50=float(np.median(r[g.index])), abs_q50=float(np.median(np.abs(r[g.index]))),
                                              within11=float(np.mean(np.abs(np.exp(r[g.index]) - 1) <= 0.11)),
                                              q05=float(np.quantile(r[g.index], .05)), q95=float(np.quantile(r[g.index], .95)))
                        for (c, st, d), g in J.groupby(['cell', 'set', 'direction'])}
    J.assign(r=r, req_fix=s0 * J.central).to_csv(OUT / f'rows_{tag}.csv', index=False)
    return out


def main():
    OUT.mkdir(exist_ok=True); check_hashes(); say('registration: ok')
    Bm = V5.load(); groups_all = Bm[GK].drop_duplicates().sort_values(GK).reset_index(drop=True)
    D = CV.table_from('base', *I6.sources()); J3 = S6.bench_J(Bm)
    S6.XD = HERE / 'anchorfix_v297' / 'out_final'; X5 = S6.s5_rows((2, 10)); X5['cell'] = 'S5'
    Xn = load_new(OUT / 'out_final')
    ood3, _ = AP.ood_rows(D); ood5, _ = AP.ood_rows(X5); oodn, reln = AP.ood_rows(Xn)
    ot3, _ = OT.ot_pred(D); ot5, _ = OT.ot_pred(X5); otn, _ = OT.ot_pred(Xn)
    res = dict(protocol='PROTOCOL_OTHERCELLS_V301.md', rows={c: {st: int(((Xn.cell == c) & (Xn.set == st)).sum()) for st in ('main', 'secondary')} for c in CELLS_NEW},
               out_of_domain_new=pd.crosstab(Xn.cell + ' ' + Xn.direction, reln.reindex(Xn.row_id).to_numpy()).to_dict())
    say('new rows:', res['rows']); say('preceding-load relation (new):', res['out_of_domain_new'])
    T0 = AP.three_cells(D, Bm, J3, groups_all, ood3 | ood5, ())                 # L: LOCO centres for the calibration
    T1 = OT.three_cells(D, Bm, J3, groups_all, ood3 | ood5, ot3)                # V300
    # G2 on S5
    g2 = {}
    for tag, C5, Cl, ref in (('L_S5', AP.build_S5(D, X5, ood3 | ood5, ()), T0['Cv'], (2, 0)), ('V300_S5', OT.build_S5(D, X5, ood3 | ood5, ot5), T1['Cv'], (10, 5))):
        s = cal_scale(C5, Cl, Bm, 0.05); X5s = X5.copy(); X5s['tkey'] = X5.tkey
        r = score(X5s, C5, s, tag); g2[tag] = dict(scale=s, FIX_all=r['FIX']['all_passed'], C0_all=r['C0']['all_passed'], expected=ref,
                                                   ok=bool((r['FIX']['all_passed'], r['C0']['all_passed']) == ref))
    res['G2'] = g2; say('G2 (S5 reproduction):', g2)
    if not all(v['ok'] for v in g2.values()):
        dump(OUT / 'summary.json', V2.clean(res)); (OUT / 'run.log').write_text('\n'.join(LOG) + '\n'); raise SystemExit('gate G2 failed')
    # main: the other cells
    oodall = ood3 | oodn
    C5L = AP.build_S5(D, Xn, oodall, ()); C5V = OT.build_S5(D, Xn, oodall, otn)
    for tag, C5, Cl in (('L', C5L, T0['Cv']), ('V300', C5V, T1['Cv'])):
        res[tag] = {}
        for tau in (0.04, 0.05, 0.06):
            s = cal_scale(C5, Cl, Bm, tau); r = score(Xn, C5, s, f'{tag}_tau{round(tau * 100)}')
            res[tag][f'tau{round(tau * 100)}'] = dict(scale=s, **r)
        x = res[tag]['tau5']
        say(f"{tag}: scale {x['scale']} | FIX other main {x['FIX']['other_main']} secondary {x['FIX']['other_secondary']} | C0 other main {x['C0']['other_main']} | "
            f"tau 4/5/6 FIX main {[res[tag][k]['FIX']['other_main'][0] for k in ('tau4', 'tau5', 'tau6')]} | int {x['FIX']['int_rate']:.3f} util {x['FIX']['util_q50']:.3f} depth max {x['FIX']['depth_max']:.3f}")
        say('   per cell (FIX tau 5):', x['FIX']['tally'])
    d = res['V300']['tau5']['FIX']['other_main'][0] - res['L']['tau5']['FIX']['other_main'][0]
    res['verdict'] = 'V300 나음' if d >= 2 else ('V300 나쁨' if d <= -2 else '비슷함'); res['difference'] = d
    say('verdict (other cells, main, FIX tau 5 %):', res['L']['tau5']['FIX']['other_main'], 'vs', res['V300']['tau5']['FIX']['other_main'], '->', res['verdict'])
    pd.set_option('display.width', 220)
    ol = pd.DataFrame({tag: {k: v['q50'] for k, v in res[tag]['tau5']['open_loop'].items()} for tag in ('L', 'V300')})
    ol['L_within11'] = pd.Series({k: v['within11'] for k, v in res['L']['tau5']['open_loop'].items()})
    ol['V300_within11'] = pd.Series({k: v['within11'] for k, v in res['V300']['tau5']['open_loop'].items()})
    ol['n'] = pd.Series({k: v['n'] for k, v in res['L']['tau5']['open_loop'].items()})
    say('open loop (median log(centre/truth), within 11 %):'); say(ol.round(3).to_string())
    dump(OUT / 'summary.json', V2.clean(res)); (OUT / 'run.log').write_text('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
