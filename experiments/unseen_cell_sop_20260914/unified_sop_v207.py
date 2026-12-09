"""V207 (PROTOCOL_UNIFIED_SOP_V207.md): cross-cell-model SOP estimator feasibility screen. Leave-one-cell-out over seven SOP cells (Samsung 30T x3,
Tesla NCA x2, A123 LFP, BYD LFP); per-direction weighted linear direct power transfer; k = max inner leave-one-cell-out predicted/truth."""
import json
import numpy as np, pandas as pd
from run_envelope import HERE, dump

OUT = HERE / 'unified_sop_v207'


def load():
    parts = []
    S = pd.read_csv(HERE / 'unified_30t_v207/pulses.csv'); S['unit'] = '30T-' + S.test.str.replace('Test#', 'T'); S['full_duration'] = True; S['bad'] = False
    parts.append(S)
    T = pd.read_csv(HERE / 'tesla_sop_v206/pulses.csv'); T = T[T.file_flag == 'regular'].copy(); T['unit'] = 'TSL-' + T.test.str.replace('Test#', 'T')
    T['rated_capacity_Ah'] = 4.8; T['chemistry'] = 'NCA'; T['horizon_s'] = 10.; T['bad'] = T.clock_reset_at_pulse_start.astype(bool); parts.append(T)
    A = pd.read_csv(HERE / 'a123_sop_v207/pulses.csv'); A['unit'] = 'A123-T4'; A['bad'] = A.segment_anomaly.notna() | ~A.search_complete.astype(bool); parts.append(A)
    B = pd.read_csv(HERE / 'byd_sop_v207/pulses.csv'); B['unit'] = 'BYD-T5'; B['bad'] = False; parts.append(B)
    cols = ['unit', 'chemistry', 'rated_capacity_Ah', 'direction', 'horizon_s', 'is_final', 'full_duration', 'bad', 'P_last_W', 'I_last_A', 'V_last_V', 'current_cap_A',
            'voltage_limit_V', 'pre_voltage_V', 'pre_temperature_C', 'filename_temp_C', 'anchor_row', 'anchor_pre_voltage_V', 'anchor_excursion_V', 'anchor_end_current_A']
    F = pd.concat([p[cols] for p in parts], ignore_index=True)
    F = F[F.is_final.astype(bool) & F.full_duration.astype(bool) & ~F.bad.astype(bool) & F.horizon_s.isin([2., 10.])].copy()
    cl = F.I_last_A.abs() >= .99 * F.current_cap_A; vl = ~cl & ((F.V_last_V - F.voltage_limit_V).abs() <= .04)
    F['regime'] = np.where(cl, 'current_limited', np.where(vl, 'voltage_limited', 'unconverged')); F = F[F.regime == 'voltage_limited'].copy()
    sg = np.where(F.direction == 'discharge', 1., -1.)
    F['hq'] = sg * (F.pre_voltage_V - F.voltage_limit_V); F['ha'] = sg * (F.anchor_pre_voltage_V - F.voltage_limit_V)
    F['Ia'] = F.anchor_end_current_A.abs(); F['ea'] = F.anchor_excursion_V; F['Pa'] = F.Ia * (F.anchor_pre_voltage_V - sg * F.ea)
    F['temp'] = F.filename_temp_C.fillna(F.pre_temperature_C.round(-1))
    F['covered'] = (F.anchor_row >= 0) & np.isfinite(F[['hq', 'ha', 'ea', 'Ia', 'Pa', 'pre_temperature_C']]).all(axis=1) & (F.hq > 0) & (F.ha > 0) & (F.ea > 1e-4) & (F.Ia >= .1 * F.rated_capacity_Ah)
    F['y'] = np.log(F.P_last_W.abs() / F.Pa)
    return F.reset_index(drop=True)


def phi(q, lfp=False):
    c = [np.ones(len(q)), np.log(q.hq / q.ha), np.log(q.ea / q.ha), 1000 / (q.pre_temperature_C + 273.15) - 1000 / 298.15, np.log(q.ea / q.Ia * q.rated_capacity_Ah), np.log(q.horizon_s / 10.)]
    if lfp: c.append((q.chemistry == 'LFP').astype(float))
    return np.column_stack(c)


def fit(q, lfp):
    w = 1. / q.groupby('unit').unit.transform('size').to_numpy(); sw = np.sqrt(w)
    return np.linalg.lstsq(phi(q, lfp) * sw[:, None], q.y.to_numpy() * sw, rcond=None)[0]


def run(F, lfp, stat):
    C = F[F.covered]; units = sorted(C.unit.unique()); preds = []; ks = []
    for d in ('discharge', 'charge'):
        Cd = C[C.direction == d]
        for u in units:
            tr = Cd[Cd.unit != u]; te = Cd[Cd.unit == u]
            if not len(te) or tr.unit.nunique() < 2: continue
            inner = []
            for v in tr.unit.unique():
                a = tr[tr.unit != v]; b = tr[tr.unit == v]; inner.append(np.exp(phi(b, lfp) @ fit(a, lfp) - b.y))
            r = np.concatenate(inner); k = float(r.max() if stat == 'max' else np.quantile(r, .99)); ks.append(dict(unit=u, direction=d, k=k, train_units=int(tr.unit.nunique())))
            w = fit(tr, lfp); pred = te.Pa * np.exp(phi(te, lfp) @ w); cmd = np.minimum(pred / k, te.current_cap_A * te.pre_voltage_V)
            preds.append(te.assign(pred_W=pred.to_numpy(), cmd_W=cmd.to_numpy(), k=k))
    P = pd.concat(preds); P['use'] = 100 * P.cmd_W / P.P_last_W.abs(); P['over'] = P.cmd_W > P.P_last_W.abs() + 1e-9
    G = P.groupby(['unit', 'direction', 'temp', 'horizon_s']).agg(n=('use', 'size'), exceed=('over', 'sum'), median_usable_pct=('use', 'median')).reset_index()
    G['pass'] = (G.exceed == 0) & (G.median_usable_pct >= 80)
    return P, G, pd.DataFrame(ks)


def main():
    OUT.mkdir(exist_ok=False); F = load(); F.to_csv(OUT / 'rows.csv', index=False)
    cov = F.groupby(['unit', 'direction']).agg(vl_finals=('covered', 'size'), covered=('covered', 'sum')).reset_index(); cov.to_csv(OUT / 'coverage.csv', index=False)
    res = {}
    for name, lfp, stat in (('primary', False, 'max'), ('diag_p99', False, 'p99'), ('diag_lfp_flag', True, 'max')):
        P, G, K = run(F, lfp, stat); P.to_csv(OUT / f'predictions_{name}.csv', index=False); G.to_csv(OUT / f'groups_{name}.csv', index=False); K.to_csv(OUT / f'k_{name}.csv', index=False)
        by = G.groupby('unit').agg(groups=('pass', 'size'), passing=('pass', 'sum'), exceed=('exceed', 'sum'), median_of_medians=('median_usable_pct', 'median')).reset_index()
        res[name] = dict(groups=int(len(G)), passing=int(G['pass'].sum()), exceed=int(G.exceed.sum()), by_unit=by.round(1).to_dict('records'), k=K.round(3).to_dict('records'))
    res.update(coverage=cov.to_dict('records'), note='feasibility screen: only anchored voltage-limited finals are scored', adopted=False)
    dump(OUT / 'verification.json', res); pd.set_option('display.width', 250)
    print(cov.to_string(index=False))
    for name in res:
        if name in ('coverage', 'note', 'adopted'): continue
        print('==', name, 'passing', res[name]['passing'], '/', res[name]['groups'], 'exceed', res[name]['exceed']); print(pd.DataFrame(res[name]['by_unit']).to_string(index=False)); print(pd.DataFrame(res[name]['k']).to_string(index=False))


if __name__ == '__main__':
    main()
