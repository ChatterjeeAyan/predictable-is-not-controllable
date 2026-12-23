"""Print compact summaries used when writing the paper. python -m gjwm.stats results"""
import sys
import pandas as pd
pd.set_option('display.width', 250)
res = sys.argv[1] if len(sys.argv) > 1 else 'results'
R = pd.read_csv(res + '/runs.csv')
L = pd.read_csv(res + '/roll.csv')
st = lambda d: d.nuis.map(lambda x: 'clean' if x == 0 else 's%g' % x) + d.rho.map(lambda x: '_r%g' % x)


def summ(exp, extra_keys=(), plan_cols=('plan_model_err_med',), cond=None):
    r = R[R.exp.isin(exp if isinstance(exp, list) else [exp])].copy()
    if cond is not None:
        r = r[cond(r)]
    r['st'] = st(r)
    l = L[L.id.isin(r.id) & (L['eval'] == 'er20') & (L.hz == 8)][['id', 'eff_r2']].drop_duplicates('id')
    r = r.merge(l, on='id', how='left')
    keys = list(extra_keys) + ['st', 'label']
    agg = dict(n=('seed', 'nunique'), eff8=('eff_r2', 'mean'))
    for c in plan_cols:
        if c in r:
            agg[c.replace('plan_', '').replace('_err_med', '')] = (c, 'mean')
    agg['nuR2'] = ('nuis_r2_ho', 'mean')
    print('=====', exp)
    print(r.groupby(keys).agg(**agg).round(2).to_string())


PC = ('plan_model_err_med', 'plan_ctrl_err_med', 'plan_probe_err_med')
what = sys.argv[2].split(',') if len(sys.argv) > 2 else ['fam', 'topo', 'scale', 'cap', 'fixed', 'remedy', 'abl', 'e9nuis', 'nuisdim', 'mix']
if 'fam' in what:
    summ(['E4_fam', 'E9_fam', 'E8_remedy'], ('fam',), cond=lambda r: r.topo == 'er')
if 'topo' in what:
    summ('E4_topo', ('topo',))
if 'scale' in what:
    summ('E5_scale', ('scale',), PC)
if 'cap' in what:
    summ('E6_capacity', ('dz', 'h'), PC)
if 'fixed' in what:
    summ('E6_fixed', (), PC)
if 'remedy' in what:
    summ('E8_remedy', (), PC)
if 'abl' in what:
    summ('E9_abl')
if 'e9nuis' in what:
    summ(['E9_nuis'])
if 'nuisdim' in what:
    summ('E2_nuisdim', ('nuis_d',), PC)
if 'mix' in what:
    summ('E2_mix', (), PC)
