"""Graph encoder / action-conditioned message-passing predictor, and the training
objectives compared in the paper (JEPA variants, reconstruction, hybrid)."""
import copy
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class GL(nn.Module):
    """Message-passing layer that uses both the signed weights W and |W|."""

    def __init__(s, h):
        super().__init__()
        s.a = nn.Linear(h, h)
        s.b = nn.Linear(h, h)
        s.u = nn.Sequential(nn.Linear(3 * h, 2 * h), nn.GELU(), nn.Linear(2 * h, h))
        s.ln = nn.LayerNorm(h)

    def forward(s, h, W, Wa):
        return s.ln(h + s.u(torch.cat([h, torch.bmm(W, s.a(h)), torch.bmm(Wa, s.b(h))], -1)))


class Enc(nn.Module):
    def __init__(s, din, h, dz, L=2):
        super().__init__()
        s.inp = nn.Linear(din, h)
        s.ls = nn.ModuleList([GL(h) for _ in range(L)])
        s.out = nn.Linear(h, dz)

    def forward(s, o, W, Wa):
        h = F.gelu(s.inp(o))
        for l in s.ls:
            h = l(h, W, Wa)
        return s.out(h)


class Pred(nn.Module):
    def __init__(s, dz, h, L=3, use_action=True):
        super().__init__()
        s.ua = use_action
        s.inp = nn.Linear(dz + 2, h)
        s.ls = nn.ModuleList([GL(h) for _ in range(L)])
        s.out = nn.Linear(h, dz)
        nn.init.zeros_(s.out.weight)
        nn.init.zeros_(s.out.bias)

    def forward(s, z, am, av, W, Wa):
        if not s.ua:
            am = torch.zeros_like(am)
            av = torch.zeros_like(av)
        h = F.gelu(s.inp(torch.cat([z, am.unsqueeze(-1), (am * av).unsqueeze(-1)], -1)))
        for l in s.ls:
            h = l(h, W, Wa)
        return z + s.out(h)


KINDS = ('jepa', 'jepa_sg', 'jepa_ema', 'jepa_vic', 'jepa_free', 'recon', 'hybrid', 'cswm', 'cswm_tn', 'dojepa', 'latsup')


class WM(nn.Module):
    """kind:
      jepa      latent prediction + SIGReg, targets from the same encoder with gradient (LeWorldModel style)
      jepa_sg   same, but targets detached (stop-gradient)
      jepa_ema  targets from an EMA copy of the encoder, no gradient (BYOL / I-JEPA style); lam=0 default
      jepa_vic  VICReg variance + covariance terms instead of SIGReg
      jepa_free JEPA whose predictor ignores the action
      recon     decoder; loss on decoded encoder output, teacher-forced and rollout predictions
      hybrid    JEPA loss + beta * reconstruction loss
      cswm      C-SWM (Kipf et al. 2020): contrastive hinge loss with negative states from the batch
      cswm_tn   same, but negatives are frames of the same trajectory at random other times (graphs differ
                across the batch, so batch negatives can be told apart by graph identity alone)
      dojepa    effect loss of Do-JEPA (Resani & Shi 2026) on top of the SIGReg JEPA: the predicted
                latent difference between the action and the null action is matched to the encoded
                difference of counterfactual simulator rollouts (privileged data)
      latsup    latent consistency with stop-gradient targets plus a head that predicts the true node
                state from encoded and predicted latents (TD-MPC-style task head; uses state labels)
    graph=False replaces W and |W| by uniform 1/n weights (graph-agnostic set model).
    """

    def __init__(s, kind, obs_d, dz=16, h=48, lam=1.0, beta=1.0, graph=True, Lenc=2, Lpred=3, ema=0.99, idw=0.0):
        super().__init__()
        assert kind in KINDS, kind
        s.kind, s.dz, s.lam, s.beta, s.graph, s.ema, s.idw = kind, dz, lam, beta, graph, ema, idw
        if idw > 0:  # inverse-dynamics head: per node, (z_t, z_{t+1}) -> (clamped?, clamp value)
            s.idh = nn.Sequential(nn.Linear(2 * dz, 2 * h), nn.GELU(), nn.Linear(2 * h, 2))
        s.enc = Enc(obs_d, h, dz, Lenc)
        s.pred = Pred(dz, h, Lpred, use_action=(kind != 'jepa_free'))
        if kind in ('recon', 'hybrid'):
            s.dec = nn.Sequential(nn.Linear(dz, 2 * h), nn.GELU(), nn.Linear(2 * h, obs_d))
        if kind == 'latsup':
            s.sdec = nn.Sequential(nn.Linear(dz, 2 * h), nn.GELU(), nn.Linear(2 * h, 1))
        if kind == 'jepa_ema':
            s.tenc = copy.deepcopy(s.enc)
            for p in s.tenc.parameters():
                p.requires_grad_(False)

    def gW(s, W):
        if s.graph:
            return W, W.abs()
        # graph-agnostic set model: every node aggregates the mean of all nodes
        n = W.shape[-1]
        u = torch.full_like(W, 1.0 / n)
        return u, u

    def encode(s, O, W):
        W, Wa = s.gW(W)
        return s.enc(O, W, Wa)

    def step(s, z, am, av, W):
        W, Wa = s.gW(W)
        return s.pred(z, am, av, W, Wa)

    @torch.no_grad()
    def ema_update(s):
        if s.kind == 'jepa_ema':
            for pt, p in zip(s.tenc.parameters(), s.enc.parameters()):
                pt.mul_(s.ema).add_(p.detach(), alpha=1 - s.ema)


def sigreg(z, M=64, K=11, tmax=4.0, nsub=1024):
    """Sketched isotropic Gaussian regulariser (LeJEPA): distance of the empirical
    characteristic function of random 1-D projections to that of N(0,1)."""
    if z.shape[0] > nsub:
        z = z[torch.randperm(z.shape[0], device=z.device)[:nsub]]
    d = z.shape[1]
    dirs = torch.randn(d, M, device=z.device)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    t = torch.linspace(-tmax, tmax, K, device=z.device)
    p = (z @ dirs).unsqueeze(-1) * t
    phi0 = torch.exp(-0.5 * t ** 2)
    err = (p.cos().mean(0) - phi0) ** 2 + p.sin().mean(0) ** 2
    return torch.trapz(err * phi0, t, dim=-1).mean()


def vicreg_reg(z, w_var=25.0, w_cov=1.0, nsub=2048):
    if z.shape[0] > nsub:
        z = z[torch.randperm(z.shape[0], device=z.device)[:nsub]]
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    v = F.relu(1 - std).mean()
    c = (z.T @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    cov = (off ** 2).sum() / z.shape[1]
    return (w_var * v + w_cov * cov) / w_var


def loss_fn(m, O, AM, AV, W, extra=None):
    B, H1, n, D = O.shape
    H = H1 - 1
    Wr = W.unsqueeze(1).expand(-1, H1, -1, -1).reshape(B * H1, n, n)
    z = m.encode(O.reshape(B * H1, n, D), Wr).reshape(B, H1, n, -1)
    zt = [m.step(z[:, k], AM[:, k], AV[:, k], W) for k in range(H)]
    zr = []
    zc = z[:, 0]
    for k in range(H):
        zc = m.step(zc, AM[:, k], AV[:, k], W)
        zr.append(zc)
    logs = {}
    if m.kind in ('cswm', 'cswm_tn'):
        # energy d(a, b) = ||a - b||^2 / (2 sigma^2), sigma = 0.5, averaged over nodes; margin gamma = 1
        d = lambda a, b: 2.0 * ((a - b) ** 2).sum(-1).mean(-1)
        perm = torch.randperm(B, device=O.device)
        if m.kind == 'cswm_tn':
            On = extra['Oneg']  # (B, H, n, D)
            zneg = m.encode(On.reshape(B * H, n, D), W.unsqueeze(1).expand(-1, H, -1, -1).reshape(B * H, n, n)).reshape(B, H, n, -1)
        L = 0.0
        for k in range(H):
            pos = d(zt[k], z[:, k + 1]).mean()
            if H > 1:
                pos = 0.5 * (pos + d(zr[k], z[:, k + 1]).mean())
            neg_z = zneg[:, k] if m.kind == 'cswm_tn' else z[perm, k]
            neg = F.relu(1.0 - d(neg_z, z[:, k + 1])).mean()
            L = L + pos + neg
        return L / H, logs
    if m.kind in ('recon', 'hybrid'):
        mse = F.mse_loss
        Lrec = mse(m.dec(z), O) + sum(mse(m.dec(zt[k]), O[:, k + 1]) for k in range(H)) / H \
            + sum(mse(m.dec(zr[k]), O[:, k + 1]) for k in range(H)) / H
        if m.kind == 'recon':
            return Lrec, logs
    if m.kind == 'jepa_ema':
        with torch.no_grad():
            Wt, Wta = m.gW(Wr)
            tgt = m.tenc(O.reshape(B * H1, n, D), Wt, Wta).reshape(B, H1, n, -1)
    elif m.kind in ('jepa_sg', 'latsup'):
        tgt = z.detach()
    else:
        tgt = z
    Ltf = sum(F.mse_loss(zt[k], tgt[:, k + 1]) for k in range(H)) / H
    Lro = sum(F.mse_loss(zr[k], tgt[:, k + 1]) for k in range(H)) / H
    L = Ltf + Lro
    zf = z.reshape(-1, m.dz)
    if m.lam > 0:
        if m.kind == 'jepa_vic':
            L = L + m.lam * vicreg_reg(zf)
        else:
            L = L + m.lam * sigreg(zf)
    if m.kind == 'hybrid':
        L = L + m.beta * Lrec
    if m.kind == 'latsup':
        X = extra['X']  # (B, H1, n) true states
        sd = lambda u: m.sdec(u).squeeze(-1)
        L = L + F.mse_loss(sd(z), X) + sum(F.mse_loss(sd(zt[k]), X[:, k + 1]) + F.mse_loss(sd(zr[k]), X[:, k + 1]) for k in range(H)) / H
    if m.kind == 'dojepa':
        Oc = extra['Ocf']  # (B, H1, n, D) counterfactual observations (null action, same noise and nuisance)
        zc_ = m.encode(Oc.reshape(B * H1, n, D), Wr).reshape(B, H1, n, -1)
        zn = z[:, 0]
        zero = torch.zeros_like(AM[:, 0])
        Leff = 0.0
        for k in range(H):
            zn = m.step(zn, zero, zero, W)
            Leff = Leff + F.mse_loss(zr[k] - zn, z[:, k + 1] - zc_[:, k + 1])
        L = L + m.beta * Leff / H
    if m.idw > 0:
        out = m.idh(torch.cat([z[:, :-1], z[:, 1:]], -1))  # (B, H, n, 2)
        Lid = F.binary_cross_entropy_with_logits(out[..., 0], AM) + ((out[..., 1] - AV) ** 2 * AM).sum() / AM.sum().clamp(min=1)
        L = L + m.idw * Lid
    return L, logs


def get_batch(D, B, H, gen, dev, kind=None):
    K = D['X'].shape[0]
    T = D['AM'].shape[1]
    idx = torch.randint(0, K, (B,), generator=gen)
    s = torch.randint(0, T - H + 1, (B,), generator=gen)
    ar = torch.arange(H + 1)
    O = D['O'][idx[:, None], s[:, None] + ar]
    AM = D['AM'][idx[:, None], s[:, None] + ar[:H]]
    AV = D['AV'][idx[:, None], s[:, None] + ar[:H]]
    W = D['W'][D['gidx'][idx]]
    extra = {}
    if kind == 'latsup':
        extra['X'] = D['X'][idx[:, None], s[:, None] + ar].to(dev)
    if kind == 'dojepa':
        extra['Ocf'] = D['Ocf'][idx, s][:, :H + 1].to(dev)
    if kind == 'cswm_tn':
        T1 = D['O'].shape[1]
        tgt = s[:, None] + 1 + torch.arange(H)
        tn = torch.randint(0, T1 - 1, (B, H), generator=gen)
        tn = tn + (tn >= tgt).long()  # any frame of the same trajectory except the target
        extra['Oneg'] = D['O'][idx[:, None], tn].to(dev)
    return O.to(dev), AM.to(dev), AV.to(dev), W.to(dev), extra


def train(kind, D, seed, obs_d, steps=1000, B=32, H=4, lam=1.0, lr=2e-3, dz=16, h=48, beta=1.0,
          graph=True, ema=0.99, wd=1e-4, dev='cpu', Lenc=2, Lpred=3, idw=0.0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 777)
    m = WM(kind, obs_d, dz, h, lam, beta, graph, Lenc, Lpred, ema, idw).to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    hist = []
    for it in range(steps):
        O, AM, AV, W, extra = get_batch(D, B, H, gen, dev, kind)
        L, _ = loss_fn(m, O, AM, AV, W, extra)
        opt.zero_grad(set_to_none=True)
        L.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        m.ema_update()
        if it % 100 == 0 or it == steps - 1:
            hist.append((it, float(L.detach())))
    m.train_time = time.time() - t0
    m.hist = hist
    return m.eval()
