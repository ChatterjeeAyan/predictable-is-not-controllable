"""Single-run driver and experiment registry.

usage: python -m gjwm.run --exp E2_nuis --worker 3 --nworkers 64 --out results
Each job writes results/<exp>/<job_id>.json; existing files are skipped (resume-safe).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import torch

from . import sim, models, evaluate as ev

DEFAULT = dict(model='jepa', H=4, lam=10.0, beta=1.0, steps=1000, lr=2e-3, dz=16, h=48, graph=True, ema=0.99,
               B=32, idw=0.0, fam='A', topo='er', nuis=0.0, nuis_d=4, rho=0.0, mix=False, n=20, G=60, K=12, T=12, seed=0,
               eval_n=(20, 50), eval_topos=(), plan=('model',), plan_tasks=2, plan_G=30, wd=1e-4, Lenc=2, Lpred=3,
               shared=0.0, drive=None, kappa=0.0, plan_topo=None)


def kind_of(model):
    return model if model in models.KINDS else None


def job_id(cfg):
    keys = sorted(k for k in cfg if k not in ('exp',))
    s = json.dumps({k: cfg[k] for k in keys}, sort_keys=True, default=str)
    return hashlib.md5(s.encode()).hexdigest()[:12]


def run_one(cfg, dev):
    c = dict(DEFAULT)
    c.update(cfg)
    seed = c['seed']
    obs = sim.ObsModel(c['nuis'], c['nuis_d'], c['rho'], c['mix'], shared=c['shared'], drive=c['drive'], kappa=c['kappa'])
    rec = dict(cfg=c)
    fam, topo = c['fam'], c['topo']
    ptopo = c['plan_topo'] or topo
    if c['model'] in ('oracle', 'random'):
        rec['plan'] = {c['model']: ev.eval_planning(None, obs, dev, c['n'], seed, G=c['plan_G'], tasks_per=c['plan_tasks'],
                                                    which=c['model'], fam=fam, topo=ptopo)}
        return rec
    t0 = time.time()
    D = sim.build_dataset(c['G'], c['K'], c['T'], c['n'], 3, obs, 100 + seed, fam, topo,
                          cf_H=c['H'] if c['model'] == 'dojepa' else 0)
    m = models.train(c['model'], D, seed, obs.D, steps=c['steps'], B=c['B'], H=c['H'], lam=c['lam'], lr=c['lr'],
                     dz=c['dz'], h=c['h'], beta=c['beta'], graph=c['graph'], ema=c['ema'], wd=c['wd'], dev=dev,
                     Lenc=c['Lenc'], Lpred=c['Lpred'], idw=c['idw'])
    rec['train_s'] = m.train_time
    rec['hist'] = m.hist
    pr = ev.fit_probes(m, D, dev)
    rec['enc_state_r2'] = pr['enc_state_r2']
    for k in ('nuis_r2', 'nuis_r2_ho'):
        if k in pr:
            rec[k] = pr[k]
    roll = {}
    for n_e in c['eval_n']:
        E = ev.make_eval_set(n_e, obs, 500 + seed + n_e, fam=fam, topo='er')
        roll['er%d' % n_e] = ev.eval_rollouts(m, pr, E, dev)
    for tp in c['eval_topos']:
        from . import nets
        E = ev.make_eval_set(20, obs, 700 + seed, fam=fam, topo=tp, G=10 if (tp in sim.REAL_GRAPHS or tp in nets.FIXED) else 30)
        roll[tp] = ev.eval_rollouts(m, pr, E, dev)
    rec['roll'] = roll
    Dv = sim.build_dataset(20, 12, c['T'], c['n'], 3, obs, 300 + seed, fam, topo)
    rec['lf'] = ev.label_free(m, Dv, dev)
    rec['lf'].update(ev.nuisance_sensitivity(m, obs, dev, n=c['n'], fam=fam, topo=topo))
    rec['plan'] = {}
    proj = None
    if 'ctrl' in c['plan']:
        proj, rec['ctrl_k'] = ev.controllable_projector(m, D, dev)
    for p in c['plan']:
        rec['plan'][p] = ev.eval_planning(m, obs, dev, c['n'], seed, G=c['plan_G'], tasks_per=c['plan_tasks'],
                                          which=p, fam=fam, topo=ptopo, probe=pr['frame'], proj=proj)
    rec['total_s'] = time.time() - t0
    return rec


# ----------------------------------------------------------------------------
# experiment registry
# ----------------------------------------------------------------------------
PL3 = ('model', 'ctrl', 'probe')
TOPOS = ('ba', 'ws', 'sbm', 'karate', 'lesmis')
SEEDS10 = tuple(range(10))
SEEDS5 = tuple(range(5))


def _add(out, exp, **kw):
    kw['exp'] = exp
    out.append(kw)


def exp_E0_main(steps=1000, tag='E0_main', hp=None, plan=('model', 'probe')):
    """Main comparison, 10 seeds. hp: per-model overrides from tuning."""
    out = []
    hp = hp or {}
    rows = [('jepa', dict(lam=10.0, H=4)), ('jepa', dict(lam=10.0, H=8)), ('jepa', dict(lam=1.0, H=4)),
            ('recon', dict(H=4)), ('recon', dict(H=8)), ('hybrid', dict(H=4, lam=10.0, beta=1.0)),
            ('jepa_free', dict(lam=10.0, H=4)), ('jepa_ema', dict(lam=0.0, H=4)),
            ('jepa', dict(lam=10.0, H=4, graph=False)), ('recon', dict(H=8, graph=False))]
    for sd in SEEDS10:
        for mdl, kw in rows:
            kw = dict(kw)
            # tuned width / latent size / learning rate (shared by all selected configs); lambda stays per row
            kw.update({k: v for k, v in hp.get('all', {}).items() if k != 'lam'})
            _add(out, tag, model=mdl, seed=sd, steps=steps, eval_n=(20, 50, 100), eval_topos=TOPOS,
                 plan=plan, **kw)
        for o in ('oracle', 'random'):
            _add(out, tag, model=o, seed=sd)
    return out


def exp_E1_tune():
    out = []
    for sd in (100, 101, 102):
        for lr in (1e-3, 2e-3, 4e-3):
            for h in (48, 96):
                for dz in (16, 32):
                    for lam in (3.0, 10.0, 30.0):
                        _add(out, 'E1_tune', model='jepa', H=4, lam=lam, lr=lr, h=h, dz=dz, seed=sd, eval_n=(20,), plan=('model',))
                    for H in (4, 8):
                        _add(out, 'E1_tune', model='recon', H=H, lr=lr, h=h, dz=dz, seed=sd, eval_n=(20,), plan=('model',))
    return out


def exp_E2_nuis():
    out = []
    rows = [('jepa', dict(lam=10.0, H=4)), ('recon', dict(H=4)), ('recon', dict(H=8)), ('hybrid', dict(H=4, lam=10.0, beta=1.0)),
            ('jepa_ema', dict(lam=0.0, H=4))]
    settings = [dict(nuis=0.0)]
    for s in (0.5, 1.0, 2.0, 4.0):
        for rho in (0.0, 0.5, 0.9, 0.99):
            settings.append(dict(nuis=s, rho=rho))
    for sd in SEEDS5:
        for st in settings:
            for mdl, kw in rows:
                _add(out, 'E2_nuis', model=mdl, seed=sd, plan=PL3, **kw, **st)
    # dimensionality of nuisance and mixing
    for sd in SEEDS5:
        for rho in (0.0, 0.9):
            for nd in (16, 64):
                for mdl, kw in rows:
                    _add(out, 'E2_nuisdim', model=mdl, seed=sd, nuis=2.0, rho=rho, nuis_d=nd, plan=PL3, **kw)
            for mdl, kw in rows:
                _add(out, 'E2_mix', model=mdl, seed=sd, nuis=2.0, rho=rho, mix=True, plan=PL3, **kw)
        _add(out, 'E2_mix', model='jepa', seed=sd, nuis=0.0, mix=True, lam=10.0, H=4, plan=PL3)
        _add(out, 'E2_mix', model='recon', seed=sd, nuis=0.0, mix=True, H=8, plan=PL3)
    return out


def exp_E3_reg():
    out = []
    regs = [('jepa', dict(lam=l)) for l in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)]
    regs += [('jepa_sg', dict(lam=1.0)), ('jepa_sg', dict(lam=10.0)),
             ('jepa_ema', dict(lam=0.0, ema=0.99)), ('jepa_ema', dict(lam=0.0, ema=0.996)), ('jepa_ema', dict(lam=10.0, ema=0.99)),
             ('jepa_vic', dict(lam=1.0)), ('jepa_vic', dict(lam=10.0))]
    for sd in SEEDS5:
        for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9), dict(fam='B')):
            for mdl, kw in regs:
                _add(out, 'E3_reg', model=mdl, seed=sd, H=4, plan=('model',), **kw, **st)
    return out


def exp_E4_families():
    out = []
    rows = [('jepa', dict(lam=10.0, H=4)), ('jepa', dict(lam=1.0, H=4)), ('recon', dict(H=4)), ('recon', dict(H=8))]
    for sd in SEEDS5:
        for fam in ('A', 'B', 'lin', 'sis', 'grn'):
            for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9)):
                for mdl, kw in rows:
                    _add(out, 'E4_fam', model=mdl, seed=sd, fam=fam, eval_topos=('ba', 'ws', 'sbm'), plan=('model',), **kw, **st)
                if st['nuis'] == 0.0:
                    _add(out, 'E4_fam', model='oracle', seed=sd, fam=fam)
        for topo in ('ba', 'sbm'):
            for mdl, kw in rows[:1] + rows[3:]:
                _add(out, 'E4_topo', model=mdl, seed=sd, topo=topo, eval_topos=('er', 'ba', 'ws', 'sbm'), plan=('model',), **kw)
    return out


def exp_E5_scale():
    out = []
    scales = dict(S=dict(), M=dict(h=128, dz=32, steps=3000, G=240), L=dict(n=50, h=256, dz=64, steps=6000, G=480, B=32))
    rows = [('jepa', dict(lam=10.0, H=4)), ('recon', dict(H=4)), ('recon', dict(H=8))]
    for sd in (0, 1, 2):
        for sn, skw in scales.items():
            for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9)):
                for mdl, kw in rows:
                    _add(out, 'E5_scale', model=mdl, seed=sd, scale=sn, eval_n=(20, 50, 100), plan=('model', 'probe'), **kw, **skw, **st)
    return out


def exp_E6_extra():
    """Capacity control (Potapov et al. 2026 caution) and fully fixed nuisance (rho=1, Sobal et al. 2022)."""
    out = []
    rows = [('jepa', dict(lam=10.0, H=4)), ('recon', dict(H=4)), ('recon', dict(H=8)), ('jepa_ema', dict(lam=0.0, H=4))]
    for sd in SEEDS5:
        for dz, h in ((32, 48), (64, 48), (32, 128), (64, 128)):
            for rho in (0.0, 0.9):
                for mdl, kw in rows:
                    _add(out, 'E6_capacity', model=mdl, seed=sd, nuis=2.0, rho=rho, dz=dz, h=h, plan=PL3, **kw)
            for mdl, kw in rows:
                _add(out, 'E6_capacity', model=mdl, seed=sd, nuis=0.0, dz=dz, h=h, plan=PL3, **kw)
        for sig in (1.0, 2.0, 4.0):
            for mdl, kw in rows + [('hybrid', dict(H=4, lam=10.0, beta=1.0))]:
                _add(out, 'E6_fixed', model=mdl, seed=sd, nuis=sig, rho=1.0, plan=PL3, **kw)
    return out


def exp_E7_dz():
    """Latent width vs. intrinsic state dimension: SIGReg asks for an isotropic Gaussian over all d_z
    channels; EMA targets do not."""
    out = []
    rows = [('jepa', dict(lam=3.0, H=4)), ('jepa', dict(lam=10.0, H=4)), ('jepa', dict(lam=30.0, H=4)),
            ('jepa_ema', dict(lam=0.0, H=4)), ('recon', dict(H=8))]
    for sd in SEEDS5:
        for dz in (2, 4, 8, 32):
            for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9)):
                for mdl, kw in rows:
                    _add(out, 'E7_dz', model=mdl, seed=sd, dz=dz, plan=PL3, **kw, **st)
    return out


def exp_E4b_ema():
    out = []
    for sd in SEEDS5:
        for fam in ('A', 'B', 'lin', 'sis', 'grn'):
            for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9)):
                _add(out, 'E4_fam', model='jepa_ema', lam=0.0, H=4, seed=sd, fam=fam, eval_topos=('ba', 'ws', 'sbm'), plan=('model', 'ctrl'), **st)
    return out


def exp_E8_remedy():
    """Training-time remedy for predictable nuisance: inverse-dynamics auxiliary loss."""
    out = []
    rows = [('jepa', dict(lam=10.0, H=4, idw=1.0)), ('jepa_ema', dict(lam=0.0, H=4, idw=1.0)), ('recon', dict(H=8, idw=1.0))]
    for sd in SEEDS5:
        for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9), dict(nuis=2.0, rho=1.0)):
            for mdl, kw in rows:
                _add(out, 'E8_remedy', model=mdl, seed=sd, plan=PL3, **kw, **st)
    return out


def exp_E9_id():
    """Generality of the inverse-dynamics result: families, ablations, 10 seeds with transfer, nuisance grid."""
    out = []
    IDM = [('jepa', dict(lam=10.0, H=4, idw=1.0)), ('jepa_ema', dict(lam=0.0, H=4, idw=1.0))]
    ST3 = (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9))
    for sd in SEEDS5:
        for fam in ('B', 'lin', 'sis', 'grn'):
            for st in ST3:
                for mdl, kw in IDM:
                    _add(out, 'E9_fam', model=mdl, seed=sd, fam=fam, eval_topos=('ba', 'ws', 'sbm'), plan=('model',), **kw, **st)
        for st in ST3:
            for mdl, kw in [('jepa', dict(lam=0.0, H=4, idw=1.0)), ('jepa', dict(lam=1.0, H=4, idw=1.0)),
                            ('jepa_sg', dict(lam=0.0, H=4, idw=1.0)),
                            ('jepa', dict(lam=10.0, H=4, idw=0.1)), ('jepa', dict(lam=10.0, H=4, idw=10.0)),
                            ('jepa_ema', dict(lam=0.0, H=4, idw=0.1)), ('jepa_ema', dict(lam=0.0, H=4, idw=10.0)),
                            ('hybrid', dict(lam=10.0, H=4, beta=1.0, idw=1.0))]:
                _add(out, 'E9_abl', model=mdl, seed=sd, plan=('model',), **kw, **st)
        for sig in (1.0, 4.0):
            for rho in (0.0, 0.9, 0.99):
                for mdl, kw in IDM:
                    _add(out, 'E9_nuis', model=mdl, seed=sd, nuis=sig, rho=rho, plan=('model',), **kw)
    for sd in SEEDS10:
        for mdl, kw in IDM:
            _add(out, 'E9_main', model=mdl, seed=sd, eval_n=(20, 50, 100), eval_topos=TOPOS, plan=('model', 'probe'), **kw)
            # same at the tuned width, to sit next to E0_tuned
            _add(out, 'E9_main_tuned', model=mdl, seed=sd, h=96, eval_n=(20, 50, 100), eval_topos=TOPOS, plan=PL3, **kw)
    return out


def exp_E10_dim():
    """Inverse dynamics under high-dimensional nuisance (E2_nuisdim, where every objective failed)."""
    out = []
    rows = [('jepa', dict(lam=10.0, H=4, idw=1.0)), ('jepa_ema', dict(lam=0.0, H=4, idw=1.0)), ('hybrid', dict(H=4, lam=10.0, beta=1.0, idw=1.0))]
    for sd in SEEDS5:
        for rho in (0.0, 0.9):
            for nd in (16, 64):
                for mdl, kw in rows:
                    _add(out, 'E10_dim', model=mdl, seed=sd, nuis=2.0, rho=rho, nuis_d=nd, plan=PL3, **kw)
    return out


# ----------------------------------------------------------------------------
# revision: correlated nuisance, baselines from the closest methods, real networks
# ----------------------------------------------------------------------------
CORE = [('recon', dict(H=8)), ('hybrid', dict(H=4, lam=10.0, beta=1.0)), ('jepa', dict(lam=10.0, H=4)),
        ('jepa_ema', dict(lam=0.0, H=4)), ('jepa', dict(lam=10.0, H=4, idw=1.0)), ('jepa_ema', dict(lam=0.0, H=4, idw=1.0))]
BASE = [('cswm', dict(H=1, lam=0.0)), ('cswm', dict(H=4, lam=0.0)), ('dojepa', dict(H=4, lam=10.0, beta=1.0)),
        ('latsup', dict(H=4, lam=0.0)), ('cswm_tn', dict(H=1, lam=0.0)), ('cswm_tn', dict(H=4, lam=0.0))]


def exp_E11_drive():
    """Action-driven distractor: controllable but irrelevant to the task. Inverse dynamics should not help."""
    out = []
    rows = CORE + [('hybrid', dict(H=4, lam=10.0, beta=1.0, idw=1.0)), ('jepa', dict(lam=1.0, H=4, idw=1.0))]
    for sd in SEEDS5:
        for kappa in (2.0, 4.0):
            for rho in (0.5, 0.9):
                for mdl, kw in rows:
                    _add(out, 'E11_drive', model=mdl, seed=sd, nuis=0.5, rho=rho, drive='act', kappa=kappa,
                         plan=('model', 'model_cons', 'probe'), **kw)
    return out


def exp_E12_shared():
    """Nuisance shared by all nodes of a graph (graph-wide drift / batch effect)."""
    out = []
    rows = CORE + [('hybrid', dict(H=4, lam=10.0, beta=1.0, idw=1.0))]
    for sd in SEEDS5:
        for rho in (0.0, 0.9):
            for mdl, kw in rows:
                _add(out, 'E12_shared', model=mdl, seed=sd, nuis=2.0, rho=rho, shared=1.0, plan=PL3, **kw)
    return out


def exp_E13_base():
    """Closest published methods in the same architecture: C-SWM, Do-JEPA effect loss, state-supervised."""
    out = []
    for sd in SEEDS10:
        for mdl, kw in BASE:
            _add(out, 'E13_main_tuned', model=mdl, seed=sd, h=96, eval_n=(20, 50, 100), eval_topos=TOPOS, plan=PL3, **kw)
    for sd in SEEDS5:
        for st in (dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9), dict(nuis=2.0, rho=1.0)):
            for mdl, kw in BASE:
                _add(out, 'E13_nuis', model=mdl, seed=sd, plan=PL3, **kw, **st)
        for fam in ('A', 'B', 'lin', 'sis', 'grn'):
            for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.0), dict(nuis=2.0, rho=0.9)):
                for mdl, kw in BASE:
                    _add(out, 'E13_fam', model=mdl, seed=sd, fam=fam, plan=('model',), **kw, **st)
    return out


REALSYS = dict(air=dict(fam='meta', topo='air_am', eval_topos=('air_am', 'air_row', 'air100'), plan_topo='air_row'),
               grid=dict(fam='kura', topo='grid118s', eval_topos=('grid118s', 'grid118', 'grid89', 'grid300'), plan_topo='grid118'))


def exp_E14_real():
    """Real networks: SIS metapopulation epidemic on the OpenFlights air network (train on subnetworks of
    the Americas, test on the rest of the world and the 100 busiest airports) and Kuramoto phase dynamics on
    power grids (train on 20-bus subnetworks of IEEE-118, test on the full IEEE-118, PEGASE-89, IEEE-300)."""
    out = []
    rows = CORE + [BASE[0], BASE[2], BASE[3], BASE[4]]
    for sd in SEEDS5:
        for sysn, sk in REALSYS.items():
            for st in (dict(nuis=0.0), dict(nuis=2.0, rho=0.9)):
                for mdl, kw in rows:
                    _add(out, 'E14_real', model=mdl, seed=sd, eval_n=(), plan=('model', 'probe'), **sk, **kw, **st)
            for mdl in ('oracle', 'random'):
                _add(out, 'E14_real', model=mdl, seed=sd, fam=sk['fam'], topo=sk['topo'], plan_topo=sk['plan_topo'])
    return out


def exp_E15_tn():
    """C-SWM with same-trajectory negatives (and the state-supervised reference) on the conditions where
    inverse dynamics was tested hardest: action-driven distractor, shared nuisance, high-dimensional nuisance."""
    out = []
    tn = [BASE[4], BASE[5]]
    for sd in SEEDS5:
        for kappa in (2.0, 4.0):
            for rho in (0.5, 0.9):
                for mdl, kw in tn + [BASE[3]]:
                    _add(out, 'E11_drive', model=mdl, seed=sd, nuis=0.5, rho=rho, drive='act', kappa=kappa,
                         plan=('model', 'model_cons', 'probe'), **kw)
        for rho in (0.0, 0.9):
            for mdl, kw in tn:
                _add(out, 'E12_shared', model=mdl, seed=sd, nuis=2.0, rho=rho, shared=1.0, plan=PL3, **kw)
            for nd in (16, 64):
                for mdl, kw in tn:
                    _add(out, 'E10_dim', model=mdl, seed=sd, nuis=2.0, rho=rho, nuis_d=nd, plan=PL3, **kw)
    return out


REGISTRY = dict(E15_tn=exp_E15_tn, E11_drive=exp_E11_drive, E12_shared=exp_E12_shared, E13_base=exp_E13_base, E14_real=exp_E14_real,
                E10_dim=exp_E10_dim, E9_id=exp_E9_id, E8_remedy=exp_E8_remedy, E7_dz=exp_E7_dz, E4b_ema=exp_E4b_ema, E6_extra=exp_E6_extra, E0_main=exp_E0_main, E1_tune=exp_E1_tune, E2_nuis=exp_E2_nuis, E3_reg=exp_E3_reg,
                E4_families=exp_E4_families, E5_scale=exp_E5_scale)


def get_jobs(exp):
    if exp == 'E0_long':
        return exp_E0_main(steps=3000, tag='E0_long')
    if exp == 'E0_tuned':
        hp = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'results', 'tuned_hp.json')))
        vals = {json.dumps({k: v for k, v in d.items() if k != 'lam'}, sort_keys=True) for d in hp.values()}
        assert len(vals) == 1, 'tuned width/lr/dz differ between models: %s' % vals
        hpk = {'all': json.loads(vals.pop())}
        return exp_E0_main(steps=1000, tag='E0_tuned', hp=hpk, plan=PL3)
    return REGISTRY[exp]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--out', default='results')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--reverse', action='store_true', help='process this worker\'s jobs in reverse order (second pool on the same list)')
    a = ap.parse_args()
    torch.set_num_threads(1)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    jobs = []
    for e in a.exp.split(','):
        jobs += get_jobs(e)
    if a.list:
        print(len(jobs))
        return
    # heavy jobs first so stragglers are short ones
    jobs = sorted(jobs, key=lambda j: -(j.get('steps', 1000) * j.get('h', 48) * j.get('n', 20)))
    my = [j for i, j in enumerate(jobs) if i % a.nworkers == a.worker]
    if a.reverse:
        my = my[::-1]
    if a.limit:
        my = my[:a.limit]
    for j in my:
        d = os.path.join(a.out, j['exp'])
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, job_id(j) + '.json')
        if os.path.exists(fn):
            continue
        t0 = time.time()
        try:
            rec = run_one(j, dev)
            rec['exp'] = j['exp']
            rec['id'] = job_id(j)
            tmp = fn + '.tmp%d' % os.getpid()
            json.dump(rec, open(tmp, 'w'))
            os.replace(tmp, fn)
            print('done', j['exp'], j.get('model'), j.get('seed'), round(time.time() - t0, 1), flush=True)
        except Exception:
            print('FAIL', json.dumps(j), flush=True)
            traceback.print_exc()
            sys.stdout.flush()


if __name__ == '__main__':
    main()
