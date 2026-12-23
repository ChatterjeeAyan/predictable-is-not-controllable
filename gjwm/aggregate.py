"""Flatten result JSONs into tidy tables.

runs.csv  : one row per trained model (config, train time, probes, label-free, planning)
roll.csv  : one row per (run, eval set, horizon)
"""
import glob
import json
import os
import sys
import pandas as pd

CFG_KEYS = ('model', 'H', 'lam', 'beta', 'idw', 'steps', 'lr', 'dz', 'h', 'graph', 'ema', 'fam', 'topo', 'nuis', 'nuis_d',
            'rho', 'mix', 'n', 'G', 'seed', 'scale', 'shared', 'drive', 'kappa', 'plan_topo')


def label(c):
    m = c['model']
    if m in ('oracle', 'random'):
        return m
    s = m
    if m.startswith('jepa') or m in ('hybrid', 'dojepa'):
        s += '_l%g' % c['lam']
    if m == 'jepa_ema':
        s += '_e%g' % c['ema']
    s += '_H%d' % c['H']
    if not c.get('graph', True):
        s += '_nograph'
    if c.get('idw', 0) > 0:
        s += '_id%g' % c['idw']
    return s


def load(root='results'):
    runs, rolls = [], []
    for fn in glob.glob(os.path.join(root, 'E*', '*.json')):
        try:
            r = json.load(open(fn))
        except Exception:
            continue
        c = r['cfg']
        base = {k: c.get(k) for k in CFG_KEYS}
        base['exp'] = r['exp']
        base['id'] = r['id']
        base['label'] = label(c)
        row = dict(base)
        for k in ('train_s', 'enc_state_r2', 'nuis_r2', 'nuis_r2_ho', 'total_s'):
            row[k] = r.get(k)
        if 'hist' in r:
            row['final_loss'] = r['hist'][-1][1]
        for k, v in r.get('lf', {}).items():
            row[k] = v
        for p, d in r.get('plan', {}).items():
            pp = 'model' if p in ('oracle', 'random') else p
            for k, v in d.items():
                row['plan_%s_%s' % (pp, k)] = v
        runs.append(row)
        for es, hd in r.get('roll', {}).items():
            for h, d in hd.items():
                rr = dict(base)
                rr['eval'] = es
                rr['hz'] = int(h)
                rr.update(d)
                rolls.append(rr)
    return pd.DataFrame(runs), pd.DataFrame(rolls)


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else 'results'
    R, L = load(root)
    R.to_csv(os.path.join(root, 'runs.csv'), index=False)
    L.to_csv(os.path.join(root, 'roll.csv'), index=False)
    print(len(R), 'runs', len(L), 'roll rows')
    print(R.groupby(['exp']).size())
