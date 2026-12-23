"""Evaluation: probes, effect accuracy, state accuracy, nuisance content of the
latents, label-free diagnostics, and latent-space planning (CEM)."""
import math
import torch
from . import sim


# ----------------------------------------------------------------------------
# probes (evaluation only; never used for training)
# ----------------------------------------------------------------------------
def qfeats(Z):
    iu = torch.triu_indices(Z.shape[1], Z.shape[1], device=Z.device)
    q = (Z.unsqueeze(2) * Z.unsqueeze(1))[:, iu[0], iu[1]]
    return torch.cat([torch.ones(len(Z), 1, device=Z.device), Z, q], 1)


def ridge_fit(Z, Y, lam=1e-1, quad=True):
    """Z: (N, dz), Y: (N,) or (N, k). Returns callable z -> y (on last dim of z)."""
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    f = (lambda u: qfeats((u - mu) / sd)) if quad else (lambda u: torch.cat([torch.ones(len(u), 1, device=u.device), (u - mu) / sd], 1))
    Phi = f(Z)
    A = Phi.T @ Phi + lam * len(Phi) * torch.eye(Phi.shape[1], device=Z.device)
    beta = torch.linalg.solve(A, Phi.T @ Y)
    dz = Z.shape[1]

    def pr(z):
        sh = z.shape[:-1]
        out = f(z.reshape(-1, dz)) @ beta
        return out.reshape(*sh, *Y.shape[1:])
    return pr


@torch.no_grad()
def fit_probes(m, D, dev, nsub=600, seed=0, roll_k=8, nroll=200):
    """Frame probe (encoded frames -> state), rollout probe (encoded + rolled-out
    latents -> state) and nuisance probe (encoded frames -> nuisance)."""
    g = torch.Generator().manual_seed(seed)
    K, T1, n = D['X'].shape
    idx = torch.randint(0, K, (nsub,), generator=g)
    t = torch.randint(0, T1, (nsub,), generator=g)
    O = D['O'][idx, t].to(dev)
    W = D['W'][D['gidx'][idx]].to(dev)
    X = D['X'][idx, t].to(dev)
    Z = m.encode(O, W)
    Zf = Z.reshape(-1, m.dz)
    out = dict(frame=ridge_fit(Zf, X.reshape(-1)))
    # in-sample frame fit quality (encoding quality)
    xp = out['frame'](Z)
    out['enc_state_r2'] = float(1 - ((xp - X) ** 2).sum() / ((X - X.mean()) ** 2).sum())
    NU = D['NU'][idx, t].to(dev)
    if NU.shape[-1] > 0 and NU.abs().sum() > 0:
        pn = ridge_fit(Zf, NU.reshape(-1, NU.shape[-1]))
        nup = pn(Z)
        out['nuis_r2'] = float(1 - ((nup - NU) ** 2).sum() / ((NU - NU.mean((0, 1))) ** 2).sum())
        # held-out nuisance R2 (more honest): fit on half, test on the other half
        h = Zf.shape[0] // 2
        pn2 = ridge_fit(Zf[:h], NU.reshape(-1, NU.shape[-1])[:h])
        nu2 = pn2(Zf[h:])
        NUt = NU.reshape(-1, NU.shape[-1])[h:]
        out['nuis_r2_ho'] = float(1 - ((nu2 - NUt) ** 2).sum() / ((NUt - NUt.mean(0)) ** 2).sum())
    # rollout probe: latents rolled out from training windows, paired with true states
    T = D['AM'].shape[1]
    kk = min(roll_k, T)
    idx2 = torch.randint(0, K, (nroll,), generator=g)
    s0 = torch.randint(0, T - kk + 1, (nroll,), generator=g)
    ar = torch.arange(kk)
    W2 = D['W'][D['gidx'][idx2]].to(dev)
    z = m.encode(D['O'][idx2, s0].to(dev), W2)
    AM = D['AM'][idx2[:, None], s0[:, None] + ar].to(dev)
    AV = D['AV'][idx2[:, None], s0[:, None] + ar].to(dev)
    Xs = D['X'][idx2[:, None], s0[:, None] + ar + 1].to(dev)
    zs = []
    for k in range(kk):
        z = m.step(z, AM[:, k], AV[:, k], W2)
        zs.append(z)
    Zr = torch.stack(zs, 1).reshape(-1, m.dz)
    out['roll'] = ridge_fit(torch.cat([Zf, Zr]), torch.cat([X.reshape(-1), Xs.reshape(-1)]))
    return out


# ----------------------------------------------------------------------------
# rollouts: effect accuracy and state accuracy
# ----------------------------------------------------------------------------
@torch.no_grad()
def roll(m, z0, AM, AV, W):
    zs = []
    z = z0
    for k in range(AM.shape[1]):
        z = m.step(z, AM[:, k], AV[:, k], W)
        zs.append(z)
    return zs


def make_eval_set(n, obs, seed, G=30, K=8, He=8, fam='A', topo='er'):
    gen = torch.Generator().manual_seed(seed)
    W = sim.rand_graphs(G, n, 3, gen, topo)
    n = W.shape[-1]
    W = W.repeat_interleave(K, 0)
    B = W.shape[0]
    s0 = sim.burn_in(W, B, n, gen, fam)
    ks = torch.randint(1, 4, (B,), generator=gen)
    AM = torch.zeros(B, He, n)
    AV = torch.zeros(B, He, n)
    for b in range(B):
        nodes = torch.randperm(n, generator=gen)[:ks[b]]
        vals = (torch.rand(len(nodes), generator=gen) * 2 - 1) * 2.0
        AM[b, :, nodes] = 1.0
        AV[b, :, nodes] = vals
    Xa = sim.simulate(W, s0, AM, AV, 0.0, fam)
    X0 = sim.simulate(W, s0, torch.zeros_like(AM), torch.zeros_like(AV), 0.0, fam)
    O0, _ = obs(s0.unsqueeze(1), gen)
    return dict(W=W, s0=s0, AM=AM, AV=AV, Xa=Xa, X0=X0, O0=O0[:, 0])


@torch.no_grad()
def eval_rollouts(m, probes, E, dev, hs=(2, 3, 5, 8)):
    W = E['W'].to(dev)
    AM, AV = E['AM'].to(dev), E['AV'].to(dev)
    Xa, X0 = E['Xa'].to(dev), E['X0'].to(dev)
    z0 = m.encode(E['O0'].to(dev), W)
    za = roll(m, z0, AM, AV, W)
    zn = roll(m, z0, torch.zeros_like(AM), torch.zeros_like(AV), W)
    down = (AM[:, 0] == 0)
    out = {}
    for h in hs:
        xr_a = Xa[:, h]
        dr = xr_a - X0[:, h]
        rec = {}
        for pname in ('frame', 'roll'):
            pr = probes[pname]
            xa = pr(za[h - 1])
            xn = pr(zn[h - 1])
            dp = xa - xn
            sfx = '' if pname == 'frame' else '_rp'
            rec['state_r2' + sfx] = float(1 - ((xa - xr_a) ** 2).sum() / ((xr_a - xr_a.mean()) ** 2).sum())
            rec['eff_r2' + sfx] = float(1 - ((dr - dp)[down] ** 2).sum() / ((dr[down] ** 2).sum() + 1e-12))
            rec['eff_cos' + sfx] = float((dr * dp)[down].sum() / (dr[down].norm() * dp[down].norm() + 1e-12))
        rec['eff_rms'] = float(dr[down].pow(2).mean().sqrt())
        # latent-space action sensitivity (label free): size of the predicted effect relative to latent spread
        zc = z0 - z0.mean((0, 1), keepdim=True)
        rec['act_sens'] = float(((za[h - 1] - zn[h - 1]) ** 2).mean() / (zc ** 2).mean().clamp(min=1e-12))
        out[h] = rec
    return out


# ----------------------------------------------------------------------------
# label-free diagnostics on held-out training-distribution trajectories
# ----------------------------------------------------------------------------
@torch.no_grad()
def label_free(m, Dv, dev, H=4, nb=256, seed=3):
    from .models import sigreg
    g = torch.Generator().manual_seed(seed)
    K, T1 = Dv['X'].shape[:2]
    idx = torch.randint(0, K, (nb,), generator=g)
    s0 = torch.randint(0, T1 - H, (nb,), generator=g)
    ar = torch.arange(H + 1)
    O = Dv['O'][idx[:, None], s0[:, None] + ar].to(dev)
    AM = Dv['AM'][idx[:, None], s0[:, None] + ar[:H]].to(dev)
    AV = Dv['AV'][idx[:, None], s0[:, None] + ar[:H]].to(dev)
    W = Dv['W'][Dv['gidx'][idx]].to(dev)
    B, H1, n, D = O.shape
    Wr = W.unsqueeze(1).expand(-1, H1, -1, -1).reshape(B * H1, n, n)
    z = m.encode(O.reshape(B * H1, n, D), Wr).reshape(B, H1, n, -1)
    zf = z.reshape(-1, m.dz)
    var = ((zf - zf.mean(0)) ** 2).sum(1).mean()
    tf = torch.stack([((m.step(z[:, k], AM[:, k], AV[:, k], W) - z[:, k + 1]) ** 2).sum(-1).mean() for k in range(H)]).mean()
    zc = z[:, 0]
    for k in range(H):
        zc = m.step(zc, AM[:, k], AV[:, k], W)
    ro = ((zc - z[:, H]) ** 2).sum(-1).mean()
    pers = ((z[:, H] - z[:, 0]) ** 2).sum(-1).mean()
    C = torch.cov(zf.T)
    ev = torch.linalg.eigvalsh(C).clamp(min=0)
    p = ev / ev.sum().clamp(min=1e-12)
    erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
    return dict(lf_tf_nmse=float(tf / var.clamp(min=1e-12)), lf_ro_nmse=float(ro / var.clamp(min=1e-12)),
                lf_ro_vs_persist=float(ro / pers.clamp(min=1e-12)), lf_erank=erank,
                lf_sigreg=float(sigreg(zf)), lf_var=float(var))


@torch.no_grad()
def nuisance_sensitivity(m, obs, dev, n=20, seed=77, G=20, fam='A', topo='er'):
    """Ratio of latent distance caused by resampling nuisance (same state) to the
    latent distance between a start state and a planning-like goal state."""
    if not obs.active:
        return dict(nuis_sens=0.0)
    gen = torch.Generator().manual_seed(seed)
    W = sim.rand_graphs(G, n, 3, gen, topo)
    n = W.shape[-1]
    s0 = sim.burn_in(W, G, n, gen, fam)
    AM = torch.zeros(G, 4, n)
    AV = torch.zeros(G, 4, n)
    for b in range(G):
        nodes = torch.randperm(n, generator=gen)[:2]
        AM[b, :, nodes] = 1.0
        AV[b, :, nodes] = (torch.rand(2, generator=gen) * 2 - 1) * 2
    sg = sim.simulate(W, s0, AM, AV, 0.0, fam)[:, -1]
    Wd = W.to(dev)
    o1, _ = obs(s0.unsqueeze(1), gen)
    o2, _ = obs(s0.unsqueeze(1), gen)
    og, _ = obs(sg.unsqueeze(1), gen)
    z1, z2, zg = (m.encode(o[:, 0].to(dev), Wd) for o in (o1, o2, og))
    dn = ((z1 - z2) ** 2).sum((1, 2)).mean()
    ds = ((z1 - zg) ** 2).sum((1, 2)).mean()
    return dict(nuis_sens=float(dn / ds.clamp(min=1e-12)))


# ----------------------------------------------------------------------------
# label-free controllable subspace (for the planning cost)
# ----------------------------------------------------------------------------
@torch.no_grad()
def controllable_projector(m, D, dev, nb=256, H=4, k_act=2, var_frac=0.95, seed=5):
    """Directions of the per-node latent space that actions move. Uses only
    observations and actions (no states): random clamps of the planner's action
    type are rolled out with and without the action from encoded training frames,
    and the top eigenvectors of the covariance of the latent differences that
    explain `var_frac` of it span the controllable subspace."""
    g = torch.Generator().manual_seed(seed)
    K, T1, n = D['X'].shape
    idx = torch.randint(0, K, (nb,), generator=g)
    t = torch.randint(0, T1, (nb,), generator=g)
    W = D['W'][D['gidx'][idx]].to(dev)
    z0 = m.encode(D['O'][idx, t].to(dev), W)
    AM = torch.zeros(nb, H, n)
    AV = torch.zeros(nb, H, n)
    for b in range(nb):
        nodes = torch.randperm(n, generator=g)[:k_act]
        AM[b, :, nodes] = 1.0
        AV[b, :, nodes] = (torch.rand(k_act, generator=g) * 2 - 1) * 2.0
    AM, AV = AM.to(dev), AV.to(dev)
    za = roll(m, z0, AM, AV, W)
    zn = roll(m, z0, torch.zeros_like(AM), torch.zeros_like(AV), W)
    dZ = torch.cat([(za[k] - zn[k]).reshape(-1, m.dz) for k in range(H)])
    C = dZ.T @ dZ / len(dZ)
    ev_, V = torch.linalg.eigh(C)
    ev_, V = ev_.flip(0), V.flip(1)
    cum = ev_.cumsum(0) / ev_.sum().clamp(min=1e-12)
    k = int((cum < var_frac).sum()) + 1
    k = min(k, m.dz)
    return V[:, :k] @ V[:, :k].T, k


# ----------------------------------------------------------------------------
# planning
# ----------------------------------------------------------------------------
def cem(score, n, H, k, dev, N=256, iters=5, ne=32, gen=None):
    logits = torch.zeros(H, n, device=dev)
    mu = torch.zeros(H, n, device=dev)
    sd = torch.full((H, n), 1.5, device=dev)
    for it in range(iters):
        u = torch.rand(N, H, n, generator=gen).to(dev)
        gmb = -torch.log(-torch.log(u.clamp(1e-9, 1 - 1e-9)))
        top = (logits + gmb).topk(k, dim=-1).indices
        mask = torch.zeros(N, H, n, device=dev).scatter_(-1, top, 1.0)
        vals = (mu + sd * torch.randn(N, H, n, generator=gen).to(dev)).clamp(-2.5, 2.5)
        c = score(mask, vals)
        el = c.topk(ne, largest=False).indices
        me, ve = mask[el], vals[el]
        freq = me.mean(0)
        logits = torch.log(0.8 * freq + 0.2 / n)
        w = me.sum(0)
        has = w > 0
        mn = (me * ve).sum(0) / w.clamp(min=1)
        var = (me * (ve - mn) ** 2).sum(0) / w.clamp(min=1)
        mu = torch.where(has, mn, mu)
        sd = torch.where(has, var.sqrt().clamp(min=0.3), sd)
    b = el[0]
    return mask[b], vals[b]


@torch.no_grad()
def eval_planning(m, obs, dev, n=20, seed=0, G=30, tasks_per=2, H=4, k=2, which='model', fam='A',
                  topo='er', probe=None, N=256, iters=5, proj=None):
    """which: model (latent cost), ctrl (latent cost in the label-free controllable
    subspace, `proj`), probe (cost in probe-decoded state; uses state labels, diagnostic
    only), oracle (true simulator), random. model_cons: latent cost, but the nuisance of
    the start and goal observations continues one history through the goal actions
    (matters only for action-driven nuisance, where the goal's distractor then carries
    a trace of the goal actions)."""
    gen = torch.Generator().manual_seed(seed + 9999)
    step = sim.FAMILIES[fam]
    res = []
    for gi in range(G):
        W = sim.rand_graphs(1, n, 3, gen, topo)
        nn_ = W.shape[-1]
        for ti in range(tasks_per):
            s0 = sim.burn_in(W, 1, nn_, gen, fam)
            nodes = torch.randperm(nn_, generator=gen)[:k]
            vals = (torch.rand(k, generator=gen) * 2 - 1) * 2.0
            AM = torch.zeros(1, H, nn_)
            AV = torch.zeros(1, H, nn_)
            AM[:, :, nodes] = 1.0
            AV[:, :, nodes] = vals
            sg = sim.simulate(W, s0, AM, AV, 0.0, fam)[:, -1]
            d0 = float((s0 - sg).norm())
            sn = sim.simulate(W, s0, torch.zeros(1, H, nn_), torch.zeros(1, H, nn_), 0.0, fam)[:, -1]
            dnoop = float((sn - sg).norm())
            Wd = W.to(dev)
            Wn = Wd.expand(N, -1, -1)
            if which in ('oracle', 'random'):
                x0d, xgd = s0.to(dev), sg.to(dev)

                def score(mask, v):
                    x = x0d.expand(N, -1)
                    for kk in range(mask.shape[1]):
                        x = sim._clip(fam, step(Wn, x))
                        x = mask[:, kk] * v[:, kk] + (1 - mask[:, kk]) * x
                    return ((x - xgd) ** 2).sum(1)
            else:
                if which == 'model_cons':
                    Xg = sim.simulate(W, s0, AM, AV, 0.0, fam)
                    Ot, _ = obs(Xg, gen, AM=AM, AV=AV)
                    O0, Og = Ot[:, :1], Ot[:, -1:]
                else:
                    Og, _ = obs(sg.unsqueeze(1), gen)
                    O0, _ = obs(s0.unsqueeze(1), gen)
                zg = m.encode(Og[:, 0].to(dev), Wd)
                z0 = m.encode(O0[:, 0].to(dev), Wd)
                if which == 'probe':
                    xg_hat = probe(zg)

                def score(mask, v):
                    z = z0.expand(N, -1, -1)
                    for kk in range(mask.shape[1]):
                        z = m.step(z, mask[:, kk], v[:, kk], Wn)
                    if which == 'probe':
                        return ((probe(z) - xg_hat) ** 2).sum(1)
                    if which == 'ctrl':
                        return (((z - zg) @ proj) ** 2).sum((1, 2))
                    return ((z - zg) ** 2).sum((1, 2))
            if which == 'random':
                mask, val = cem(lambda a, b: torch.rand(N, generator=gen).to(dev), nn_, H, k, dev, N=N, iters=1, ne=1, gen=gen)
            else:
                mask, val = cem(score, nn_, H, k, dev, N=N, iters=iters, gen=gen)
            sf = sim.simulate(W, s0, mask.cpu().unsqueeze(0), val.cpu().unsqueeze(0), 0.0, fam)[:, -1]
            res.append((float((sf - sg).norm()) / d0, dnoop / d0))
    r = torch.tensor(res)
    return dict(err_med=float(r[:, 0].median()), err_mean=float(r[:, 0].mean()),
                succ=float((r[:, 0] < 0.5).float().mean()), noop_med=float(r[:, 1].median()))
