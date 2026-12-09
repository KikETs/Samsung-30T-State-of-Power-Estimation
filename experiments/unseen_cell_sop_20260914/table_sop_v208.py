"""V208 (PROTOCOL_TABLE_SOP_V208.md): unified SOP from a per-cell-model ECM table plus a measured-anchor correction, scored leave-one-cell-out over
the five SOP cells that have an independent table (Samsung 30T x3, Tesla 2170 x2)."""
import json
import numpy as np, pandas as pd
from run_envelope import HERE, dump
import unified_sop_v207 as U

OUT = HERE / 'table_sop_v208'
TAB = {'30T': pd.read_csv(HERE / 'ecm_tables_v208/samsung30t.csv'), 'TSL': pd.read_csv(HERE / 'ecm_tables_v208/tesla2170.csv')}
OCV = {'30T': pd.read_csv(HERE / 'ecm_tables_v208/samsung30t_ocv.csv'), 'TSL': pd.read_csv(HERE / 'ecm_tables_v208/tesla2170_ocv.csv')}
for k in TAB: TAB[k]['c_rate'] = TAB[k].c_rate.round(2)


def soc_from_v(model, T, v):
    o = OCV[model]; t = min(sorted(o.T_nominal_C.unique()), key=lambda x: abs(x - T)); q = o[o.T_nominal_C == t].sort_values('ocv_V')
    return float(np.interp(v, q.ocv_V.to_numpy(), q.soc.to_numpy()))


def reff(model, T, d, soc, I, h):
    q = TAB[model]; t = min(sorted(q.T_nominal_C.unique()), key=lambda x: abs(x - T)); q = q[(q.T_nominal_C == t) & (q.direction == d)]
    if not len(q): return np.nan
    cr = abs(I) / q.capacity_Ah.iloc[0]; out = []
    for c in sorted(q.c_rate.unique()):
        s = q[q.c_rate == c].sort_values('soc')
        if len(s) < 2: continue
        g = lambda col: float(np.interp(soc, s.soc, s[col]))
        out.append((c, g('R0_ohm') + g('R1_ohm') * (1 - np.exp(-h / max(g('tau1_s'), 1e-6))) + g('R2_ohm') * (1 - np.exp(-h / max(g('tau2_s'), 1e-6)))))
    if not out: return np.nan
    cs = np.array([c for c, _ in out]); Rs = np.array([R for _, R in out])
    return float(np.exp(np.interp(np.log(np.clip(cr, cs.min(), cs.max())), np.log(cs), np.log(Rs))))


def solve(model, T, d, Vpre, h, vlim, cap, c):
    soc = soc_from_v(model, T, Vpre); I = cap * .5
    for _ in range(30):
        R = reff(model, T, d, soc, I, h)
        if not np.isfinite(R) or R <= 0: return np.nan
        I = .5 * I + .5 * min(abs(Vpre - vlim) / (R * c), cap)
    return float(vlim * I)


def prepare():
    F = U.load(); F = F[F.covered & F.unit.str.startswith(('30T', 'TSL'))].copy()
    F['model'] = np.where(F.unit.str.startswith('30T'), '30T', 'TSL')
    rows = []
    for r in F.itertuples():
        soc_a = soc_from_v(r.model, r.pre_temperature_C, r.anchor_pre_voltage_V)
        Rt = reff(r.model, r.pre_temperature_C, r.direction, soc_a, r.Ia, r.horizon_s); Rm = r.ea / r.Ia
        c = Rm / Rt if np.isfinite(Rt) and Rt > 0 else np.nan
        p = solve(r.model, r.pre_temperature_C, r.direction, r.pre_voltage_V, r.horizon_s, r.voltage_limit_V, r.current_cap_A, c) if np.isfinite(c) else np.nan
        rows.append(dict(c=c, R_meas_anchor=Rm, R_table_anchor=Rt, P_base=p))
    F = pd.concat([F.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    F = F[np.isfinite(F.c) & np.isfinite(F.P_base) & (F.P_base > 0)].copy()
    F['y'] = np.log(F.P_last_W.abs() / F.P_base)
    return F


def phi(q):
    return np.column_stack([np.ones(len(q)), np.log(q.c), np.log(q.hq / q.ha), 1000 / (q.pre_temperature_C + 273.15) - 1000 / 298.15, np.log(q.horizon_s / 10.)])


def fit(q):
    w = 1. / q.groupby('unit').unit.transform('size').to_numpy(); sw = np.sqrt(w)
    return np.linalg.lstsq(phi(q) * sw[:, None], q.y.to_numpy() * sw, rcond=None)[0]


def score(F, learned, stat):
    preds = []; ks = []
    for d in ('discharge', 'charge'):
        Fd = F[F.direction == d]
        for u in sorted(Fd.unit.unique()):
            tr = Fd[Fd.unit != u]; te = Fd[Fd.unit == u]
            if not len(te) or tr.unit.nunique() < 2: continue
            inner = []
            for v in tr.unit.unique():
                a = tr[tr.unit != v]; b = tr[tr.unit == v]
                r = np.exp(phi(b) @ fit(a) - b.y) if learned else np.exp(-b.y)
                inner.append(r)
            r = np.concatenate(inner); k = float(r.max() if stat == 'max' else np.quantile(r, .99)); ks.append(dict(unit=u, direction=d, k=k))
            pred = te.P_base * (np.exp(phi(te) @ fit(tr)) if learned else 1.)
            cmd = np.minimum(pred / k, te.current_cap_A * te.pre_voltage_V)
            preds.append(te.assign(pred_W=pred.to_numpy(), cmd_W=cmd.to_numpy(), k=k))
    P = pd.concat(preds); P['use'] = 100 * P.cmd_W / P.P_last_W.abs(); P['over'] = P.cmd_W > P.P_last_W.abs() + 1e-9
    G = P.groupby(['unit', 'direction', 'temp', 'horizon_s']).agg(n=('use', 'size'), exceed=('over', 'sum'), median_usable_pct=('use', 'median')).reset_index()
    G['pass'] = (G.exceed == 0) & (G.median_usable_pct >= 80)
    return P, G, pd.DataFrame(ks)


def main():
    OUT.mkdir(exist_ok=False); F = prepare(); F.to_csv(OUT / 'rows.csv', index=False)
    res = {}
    for name, learned, stat in (('primary', True, 'max'), ('diag_no_learning', False, 'max'), ('diag_p99', True, 'p99')):
        P, G, K = score(F, learned, stat); P.to_csv(OUT / f'predictions_{name}.csv', index=False); G.to_csv(OUT / f'groups_{name}.csv', index=False)
        by = G.groupby('unit').agg(groups=('pass', 'size'), passing=('pass', 'sum'), exceed=('exceed', 'sum'), median_of_medians=('median_usable_pct', 'median')).reset_index()
        res[name] = dict(groups=int(len(G)), passing=int(G['pass'].sum()), exceed=int(G.exceed.sum()), by_unit=by.round(1).to_dict('records'), k=K.round(3).to_dict('records'))
    res.update(rows=len(F), by_unit_rows=F.groupby(['unit', 'direction']).size().to_dict().__str__(), c_median=F.groupby('unit').c.median().round(3).to_dict(),
               note='tables from cells other than the evaluated cell; A123 and BYD have no independent table and are excluded', adopted=False)
    dump(OUT / 'verification.json', res); pd.set_option('display.width', 250)
    for name in ('primary', 'diag_no_learning', 'diag_p99'):
        print('==', name, res[name]['passing'], '/', res[name]['groups'], 'exceed', res[name]['exceed'])
        print(pd.DataFrame(res[name]['by_unit']).to_string(index=False)); print(pd.DataFrame(res[name]['k']).to_string(index=False))
    print(pd.read_csv(OUT / 'groups_primary.csv').round(1).to_string(index=False))


if __name__ == '__main__':
    main()
