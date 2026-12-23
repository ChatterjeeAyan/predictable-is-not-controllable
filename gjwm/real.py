"""Held-out two-gene perturbation prediction on Norman et al. (2019).

Two training modes:
  mean : control mean profile -> condition mean profile (low-noise targets)
  cell : random control cell -> random cell of the condition (targets carry
         single-cell technical and biological noise that no model can predict)
The action is the mask of perturbed genes. The JEPA predicts the encoded target;
the reconstruction model decodes its prediction to expression.

usage: python -m gjwm.real --worker k --nworkers N --data norman.npz --out results/R_norman
"""
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .models import sigreg
from .evaluate import ridge_fit


def load(fn):
    d = np.load(fn, allow_pickle=True)
    G = list(d['genes'])
    conds = list(d['conds'])
    R = dict(G=G, gi={g: i for i, g in enumerate(G)}, conds=conds, M=torch.tensor(d['means']),
             cstd=torch.tensor(d['ctrl_std']), A=torch.tensor(d['adj']), A_go=torch.tensor(d['adj_go']),
             cells=torch.tensor(d['cells'].astype(np.float32)), cell_cond=torch.tensor(d['cell_cond']))
    R['ci'] = conds.index('control')
    R['ctrl'] = R['M'][R['ci']]
    R['singles'] = {c: i for i, c in enumerate(conds) if c != 'control' and '_' not in c}
    R['doubles'] = [i for i, c in enumerate(conds) if '_' in c]
    R['cells_by'] = {}
    for ci in range(len(conds)):
        R['cells_by'][ci] = torch.where(R['cell_cond'] == ci)[0]
    return R


class DGL(nn.Module):
    def __init__(s, h):
        super().__init__()
        s.a = nn.Linear(h, h)
        s.b = nn.Linear(h, h)
        s.u = nn.Sequential(nn.Linear(3 * h, 2 * h), nn.GELU(), nn.Linear(2 * h, h))
        s.ln = nn.LayerNorm(h)

    def forward(s, h, A, Aa):
        return s.ln(h + s.u(torch.cat([h, torch.einsum('ij,bjh->bih', A, s.a(h)), torch.einsum('ij,bjh->bih', Aa, s.b(h))], -1)))


class Enc(nn.Module):
    def __init__(s, din, h, dz, L=2):
        super().__init__()
        s.inp = nn.Linear(din, h)
        s.ls = nn.ModuleList([DGL(h) for _ in range(L)])
        s.out = nn.Linear(h, dz)

    def forward(s, o, A, Aa):
        h = F.gelu(s.inp(o))
        for l in s.ls:
            h = l(h, A, Aa)
        return s.out(h)


class Pred(nn.Module):
    def __init__(s, dz, h, L=3):
        super().__init__()
        s.inp = nn.Linear(dz + 1, h)
        s.ls = nn.ModuleList([DGL(h) for _ in range(L)])
        s.out = nn.Linear(h, dz)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)

    def forward(s, z, am, A, Aa):
        h = F.gelu(s.inp(torch.cat([z, am.unsqueeze(-1)], -1)))
        for l in s.ls:
            h = l(h, A, Aa)
        return z + s.out(h)


class RW(nn.Module):
    def __init__(s, kind, dz=16, h=48, lam=1.0, idw=0.0):
        super().__init__()
        s.kind, s.dz, s.lam, s.idw = kind, dz, lam, idw
        if idw > 0:  # inverse dynamics: which genes were perturbed, from (z_control, z_perturbed)
            s.idh = nn.Sequential(nn.Linear(2 * dz, 2 * h), nn.GELU(), nn.Linear(2 * h, 1))
        s.enc = Enc(3, h, dz)
        s.pred = Pred(dz, h)
        if kind == 'recon':
            s.dec = nn.Sequential(nn.Linear(dz, 2 * h), nn.GELU(), nn.Linear(2 * h, 1))


def feats(x, cstd):
    return torch.stack([x, cstd.expand_as(x), torch.ones_like(x)], -1)


def masks(R, idx_list, dev):
    am = torch.zeros(len(idx_list), len(R['G']), device=dev)
    for b, ci in enumerate(idx_list):
        c = R['conds'][ci]
        if c != 'control':
            for p in c.split('_'):
                am[b, R['gi'][p]] = 1.0
    return am


def sample_pairs(R, pool, B, mode, gen, dev):
    b = torch.randint(0, len(pool), (B,), generator=gen)
    cis = [pool[i] for i in b.tolist()]
    if mode == 'mean':
        x0 = R['ctrl'].unsqueeze(0).expand(B, -1)
        xt = R['M'][cis]
    else:
        cc = R['cells_by'][R['ci']]
        x0 = R['cells'][cc[torch.randint(0, len(cc), (B,), generator=gen)]]
        xt = torch.stack([R['cells'][R['cells_by'][ci][torch.randint(0, len(R['cells_by'][ci]), (1,), generator=gen)]][0] for ci in cis])
    return x0.to(dev), xt.to(dev), cis


def train(kind, R, train_idx, seed, mode, graph, steps=2000, B=32, lam=1.0, lr=2e-3, dev='cuda', idw=0.0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 5)
    m = RW(kind, lam=lam, idw=idw).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    A = (R['A'] if graph == 'coexp' else R['A_go']).to(dev)
    Aa = A.abs()
    cstd = R['cstd'].to(dev)
    pool = list(train_idx) + [R['ci']]
    for it in range(steps):
        x0, xt, cis = sample_pairs(R, pool, B, mode, gen, dev)
        am = masks(R, cis, dev)
        z0 = m.enc(feats(x0, cstd), A, Aa)
        zt = m.enc(feats(xt, cstd), A, Aa)
        zp = m.pred(z0, am, A, Aa)
        if kind == 'recon':
            L = F.mse_loss(m.dec(zp).squeeze(-1), xt) + F.mse_loss(m.dec(zt).squeeze(-1), xt)
        else:
            L = F.mse_loss(zp, zt) + (lam * sigreg(zt.reshape(-1, m.dz)) if lam > 0 else 0.0)
        if idw > 0:
            lg = m.idh(torch.cat([z0, zt], -1)).squeeze(-1)
            L = L + idw * F.binary_cross_entropy_with_logits(lg, am, pos_weight=torch.tensor(100.0, device=dev))
        opt.zero_grad(set_to_none=True)
        L.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        sched.step()
    m.A, m.Aa, m.cstd = A, Aa, cstd
    return m.eval()


@torch.no_grad()
def predict(m, R, te, train_idx, mode, dev, n_ctrl=256, seed=0):
    A, Aa, cstd = m.A, m.Aa, m.cstd
    gen = torch.Generator().manual_seed(seed)
    if mode == 'mean':
        X0 = R['ctrl'].unsqueeze(0).to(dev)
    else:
        cc = R['cells_by'][R['ci']]
        X0 = R['cells'][cc[torch.randperm(len(cc), generator=gen)[:n_ctrl]]].to(dev)
    z0 = m.enc(feats(X0, cstd), A, Aa)
    if m.kind == 'recon':
        rd = lambda z: m.dec(z).squeeze(-1)
    else:
        # probe fitted on encoded training profiles (means or cells) -> expression, evaluation only
        pool = list(train_idx) + [R['ci']]
        if mode == 'mean':
            Xp = R['M'][pool]
        else:
            idx = torch.cat([R['cells_by'][ci][:16] for ci in pool])
            Xp = R['cells'][idx[torch.randperm(len(idx), generator=gen)[:600]]]
        Xp = Xp.to(dev)
        Zp = m.enc(feats(Xp, cstd), A, Aa).reshape(-1, m.dz)
        pr = ridge_fit(Zp, Xp.reshape(-1))
        rd = lambda z: pr(z)
    base = rd(z0).mean(0)
    out = []
    for ci in te:
        am = masks(R, [ci], dev).expand(len(X0), -1)
        out.append(rd(m.pred(z0, am, A, Aa)).mean(0) - base)
    return torch.stack(out).cpu()


def metrics(R, te, pred, true):
    out = []
    pc = lambda a, b: float(((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()).norm() * (b - b.mean()).norm() + 1e-9))
    for ci, p, t in zip(te, pred, true):
        pg = [R['gi'][q] for q in R['conds'][ci].split('_')]
        top = torch.topk(t.abs(), 20).indices
        tn = t.abs().clone()
        tn[pg] = -1
        topn = torch.topk(tn, 20).indices
        out.append(dict(mse_all=float(((p - t) ** 2).mean()), mse_top20=float(((p[top] - t[top]) ** 2).mean()),
                        pear_all=pc(p, t), pear_top20=pc(p[top], t[top]), pear_top20_np=pc(p[topn], t[topn]),
                        mse_top20_np=float(((p[topn] - t[topn]) ** 2).mean()),
                        sign_top20_np=float((torch.sign(p[topn]) == torch.sign(t[topn])).float().mean())))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


def jobs():
    J = []
    for sd in (0, 1, 2):
        for f in range(5):
            J.append(dict(seed=sd, fold=f, method='baselines'))
            for mode in ('mean', 'cell'):
                for graph in ('coexp', 'go'):
                    for kind, lam in (('recon', 0.0), ('jepa', 1.0), ('jepa', 10.0), ('jepa', 0.0)):
                        J.append(dict(seed=sd, fold=f, method='%s_l%g' % (kind, lam), kind=kind, lam=lam, mode=mode, graph=graph))
                    J.append(dict(seed=sd, fold=f, method='jepa_l10_id1', kind='jepa', lam=10.0, mode=mode, graph=graph, idw=1.0))
    return J


def run_job(R, j, dev, steps):
    rng = np.random.default_rng(j['seed'])
    dbl = np.array(R['doubles'])
    parts = np.array_split(rng.permutation(len(dbl)), 5)
    te = list(dbl[parts[j['fold']]])
    tr_d = list(np.setdiff1d(dbl, te))
    train_idx = list(R['singles'].values()) + tr_d
    tdel = R['M'][te] - R['ctrl']
    res = []
    if j['method'] == 'baselines':
        sing = lambda c: R['M'][R['singles'][c]] - R['ctrl']
        add = torch.stack([sum(sing(p) for p in R['conds'][i].split('_')) for i in te])
        meand = (R['M'][train_idx] - R['ctrl']).mean(0, keepdim=True).expand(len(te), -1)
        # mean of training double-perturbation residuals added to the additive prediction
        for name, v in (('no_change', torch.zeros_like(tdel)), ('mean_delta', meand), ('additive', add)):
            r = dict(j, method=name)
            r.update(metrics(R, te, v, tdel))
            res.append(r)
        return res
    t0 = time.time()
    m = train(j['kind'], R, train_idx, j['seed'] * 10 + j['fold'], j['mode'], j['graph'], steps=steps, lam=j['lam'], dev=dev,
              idw=j.get('idw', 0.0))
    sing_names = sorted({q for i in te for q in R['conds'][i].split('_')})
    sing_idx = [R['singles'][q] for q in sing_names]
    pall = predict(m, R, list(te) + sing_idx, train_idx, j['mode'], dev)
    p = pall[:len(te)]
    ps = {q: pall[len(te) + k] for k, q in enumerate(sing_names)}
    r = dict(j)
    r.update(metrics(R, te, p, tdel))
    # genetic interaction: deviation from additivity, predicted with the model's own single effects
    sing = lambda c: R['M'][R['singles'][c]] - R['ctrl']
    add = torch.stack([sum(sing(q) for q in R['conds'][i].split('_')) for i in te])
    int_true = tdel - add
    int_hat = p - torch.stack([sum(ps[q] for q in R['conds'][i].split('_')) for i in te])
    r.update(interaction_metrics(int_hat, int_true))
    # additive prediction corrected by the model-predicted interaction
    for k, v in metrics(R, te, add + int_hat, tdel).items():
        r['addint_' + k] = v
    r['time'] = time.time() - t0
    return [r]


def interaction_metrics(ih, it):
    pc = lambda a, b: float(((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()).norm() * (b - b.mean()).norm() + 1e-9))
    o = []
    for a, b in zip(ih, it):
        top = torch.topk(b.abs(), 20).indices
        o.append(dict(int_pear_top20=pc(a[top], b[top]), int_pear_all=pc(a, b),
                      int_r2_top20=float(1 - ((a[top] - b[top]) ** 2).sum() / (b[top] ** 2).sum())))
    return {k: float(np.mean([x[k] for x in o])) for k in o[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=2000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    R = load(a.data)
    os.makedirs(a.out, exist_ok=True)
    J = jobs()
    for i, j in enumerate(J):
        if i % a.nworkers != a.worker:
            continue
        fn = os.path.join(a.out, hashlib.md5(json.dumps(j, sort_keys=True).encode()).hexdigest()[:12] + '.json')
        if os.path.exists(fn):
            continue
        res = run_job(R, j, dev, a.steps)
        json.dump(res, open(fn, 'w'))
        print('done', j, res[-1].get('pear_top20_np'), flush=True)


if __name__ == '__main__':
    main()
