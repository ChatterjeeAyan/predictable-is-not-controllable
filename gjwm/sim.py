"""Graph dynamical systems with node-clamp interventions, observed through noisy
nonlinear features plus nuisance channels.

All dynamics are written in a normalised state coordinate s (roughly in [-2, 2])
so that clamp values, observation features and accuracies are comparable across
families. A clamp (do-operation) overrides the state of the selected nodes after
the update:  s_{t+1} = m * v + (1 - m) * (f_W(s_t) + noise).
"""
import math
import numpy as np
import torch

DT = 0.4
PHI_A = torch.tensor([0.5, 0.8, 1.2, 1.6, 2.0, 2.5])
PHI_B = torch.tensor([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
N_FEAT = 6


# ----------------------------------------------------------------------------
# dynamics families (normalised coordinates)
# ----------------------------------------------------------------------------
def _bmv(W, s):
    return torch.bmm(W, s.unsqueeze(-1)).squeeze(-1)


def step_A(W, s):  # continuous-time recurrent network (main family of the draft)
    return s + DT * (-s + torch.tanh(1.5 * _bmv(W, s)))


def step_B(W, s):  # softsign update with a different drift
    u = 2.5 * _bmv(W, s)
    return s + DT * (-0.6 * s + 0.4 * torch.tanh(s) + 1.5 * u / (1 + u.abs()))


def step_lin(W, s):  # stable linear network
    return s + DT * (-s + 0.9 * _bmv(W, s))


def step_sis(W, s):  # SIS epidemic (Barzel & Barabasi 2013 family), x in [0,1], s = 4x - 2
    x = ((s + 2) / 4).clamp(0, 1)
    A = W.abs()
    x = x + DT * (-1.0 * x + 1.5 * (1 - x) * _bmv(A, x))
    return 4 * x.clamp(0, 1) - 2


def step_grn(W, s):  # Michaelis-Menten gene regulation (Barzel & Barabasi 2013), x >= 0, s = x/0.75 - 2
    x = (0.75 * (s + 2)).clamp(min=0)
    A = W.abs()
    x = x + DT * (-x + 1.6 * _bmv(A, x ** 2 / (1 + x ** 2)))
    return x.clamp(min=0) / 0.75 - 2


def _rownorm(W):
    A = W.abs()
    return A / A.sum(-1, keepdim=True).clamp(min=1e-6)


def step_meta(W, s):  # metapopulation SIS on a mobility network: local + imported infection, x in [0,1], s = 4x - 2
    x = ((s + 2) / 4).clamp(0, 1)
    x = x + DT * (-x + 1.6 * (1 - x) * (0.5 * x + 0.5 * _bmv(_rownorm(W), x)))
    return 4 * x.clamp(0, 1) - 2


def step_kura(W, s):  # Kuramoto phase dynamics on a power-grid topology (identical oscillators), phase = 0.7 s
    P = _rownorm(W)
    th = 0.7 * s  # clamp range [-2, 2] -> phases within 2.8 rad of each other, below pi
    coup = (P * torch.sin(th.unsqueeze(-1) - th.unsqueeze(-2))).sum(-1)
    return s - DT * 1.5 * coup / 0.7


FAMILIES = dict(A=step_A, B=step_B, lin=step_lin, sis=step_sis, grn=step_grn, meta=step_meta, kura=step_kura)
CLIP = dict(A=None, B=None, lin=None, sis=(-2.0, 2.0), grn=(-2.0, None), meta=(-2.0, 2.0), kura=None)


def _clip(fam, s):
    c = CLIP[fam]
    if c is None:
        return s
    return s.clamp(min=c[0], max=c[1])


# ----------------------------------------------------------------------------
# graph topologies (weighted, directed, W[i, j] = influence of j on i)
# ----------------------------------------------------------------------------
def _er_mask(n, deg, rng):
    m = (rng.random((n, n)) < deg / n).astype(np.float32)
    np.fill_diagonal(m, 0)
    return m


def _nx_mask(kind, n, deg, rng):
    import networkx as nx
    seed = int(rng.integers(1 << 31))
    if kind == 'ba':
        g = nx.barabasi_albert_graph(n, max(1, int(round(deg / 2))), seed=seed)
    elif kind == 'ws':
        k = max(2, int(round(deg)) // 2 * 2)
        g = nx.watts_strogatz_graph(n, k, 0.1, seed=seed)
    elif kind == 'sbm':
        b = 4 if n >= 40 else 2
        sizes = [n // b + (1 if i < n % b else 0) for i in range(b)]
        p_in = min(0.95, 0.8 * deg * b / n)
        p_out = 0.2 * deg / n
        P = [[p_in if i == j else p_out for j in range(b)] for i in range(b)]
        g = nx.stochastic_block_model(sizes, P, seed=seed)
    elif kind == 'karate':
        g = nx.karate_club_graph()
    elif kind == 'lesmis':
        g = nx.les_miserables_graph()
    elif kind == 'florentine':
        g = nx.florentine_families_graph()
    elif kind == 'davis':
        g = nx.davis_southern_women_graph()
    else:
        raise ValueError(kind)
    g = nx.convert_node_labels_to_integers(g)
    A = nx.to_numpy_array(g, weight=None).astype(np.float32)
    A = (A > 0).astype(np.float32)
    np.fill_diagonal(A, 0)
    # random orientation thinning: keep each direction with prob 0.75 so the graph is directed
    keep = (rng.random(A.shape) < 0.75).astype(np.float32)
    return A * keep


REAL_GRAPHS = ('karate', 'lesmis', 'florentine', 'davis')


def rand_graphs(G, n, deg, gen, topo='er'):
    """Returns (G, n, n) float tensor. `gen` is a torch.Generator (CPU). For real
    topologies n is ignored (taken from the graph)."""
    if topo == 'er':
        mask = (torch.rand(G, n, n, generator=gen) < deg / n).float() * (1 - torch.eye(n))
        return torch.randn(G, n, n, generator=gen) * mask / math.sqrt(deg)
    rng = np.random.default_rng(int(torch.randint(0, 1 << 31, (1,), generator=gen)))
    from . import nets
    if topo in nets.REALW:
        return torch.from_numpy(np.stack(nets.sample(topo, G, n, rng)))
    Ws = []
    for _ in range(G):
        m = _nx_mask(topo, n, deg, rng)
        d = max(1.0, m.sum(1).mean())
        w = rng.standard_normal(m.shape).astype(np.float32) * m / math.sqrt(d)
        Ws.append(torch.from_numpy(w))
    return torch.stack(Ws)


# ----------------------------------------------------------------------------
# simulation and observation
# ----------------------------------------------------------------------------
def simulate(W, s0, AM, AV, sigma, fam='A', gen=None, eps=None):
    """eps: optional pre-drawn process noise (B, T, n), already scaled; overrides sigma."""
    step = FAMILIES[fam]
    xs = [s0]
    s = s0
    for t in range(AM.shape[1]):
        s = step(W, s)
        if eps is not None:
            s = s + eps[:, t]
        elif sigma > 0:
            s = s + sigma * torch.randn(s.shape, generator=gen)
        s = _clip(fam, s)
        s = AM[:, t] * AV[:, t] + (1 - AM[:, t]) * s
        xs.append(s)
    return torch.stack(xs, 1)


def burn_in(W, B, n, gen, fam='A'):
    s = _clip(fam, 0.8 * torch.randn(B, n, generator=gen))
    step = FAMILIES[fam]
    for _ in range(5):
        s = _clip(fam, step(W, s))
    return s


class ObsModel:
    """Per-node observation: 6 tanh features of the state + nuisance channels.

    nuis_std: std of nuisance; nuis_d: number of nuisance channels; rho: AR(1)
    coefficient of the nuisance over time (0 = iid, unpredictable; ->1 = slow,
    predictable). mix: if True, apply a fixed random orthogonal rotation to the
    concatenated per-node feature vector so nuisance is not axis-aligned.
    shared: share w in [0, 1] of the nuisance variance that comes from one factor
    common to all nodes of a graph (graph-wide drift, like a batch effect).
    drive='act': action-driven distractor. Each node's nuisance channels follow
        nu_{t+1} = rho nu_t + (1 - rho) kappa c (m_t v_t) + sqrt(1 - rho^2) nuis_std eps,
    i.e. they integrate the clamps applied to that node (fixed gains c), but never
    feed back on the state. Without known actions (single frames, goals) the
    history is a burn-in of 20 random training-type clamps, so the distractor of a
    goal observation is unrelated to the task.
    """

    def __init__(self, nuis_std=0.0, nuis_d=4, rho=0.0, mix=False, mix_seed=12345, obs_noise=0.02,
                 shared=0.0, drive=None, kappa=0.0):
        self.nuis_std, self.nuis_d, self.rho, self.mix, self.obs_noise = nuis_std, nuis_d, rho, mix, obs_noise
        self.shared, self.drive, self.kappa = shared, drive, kappa
        self.D = N_FEAT + nuis_d
        self.gain = torch.linspace(1.0, -1.0, nuis_d) if nuis_d > 1 else torch.ones(nuis_d)
        if mix:
            g = torch.Generator().manual_seed(mix_seed)
            Q, _ = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
            self.Q = Q
        else:
            self.Q = None

    @property
    def active(self):
        return self.nuis_d > 0 and (self.nuis_std > 0 or (self.drive == 'act' and self.kappa > 0))

    def _ar(self, B, T1, n, gen):
        e = torch.randn(B, T1, n, self.nuis_d, generator=gen)
        if self.shared > 0:
            g = torch.randn(B, T1, 1, self.nuis_d, generator=gen)
            e = math.sqrt(self.shared) * g + math.sqrt(1 - self.shared) * e
        return e

    def nuisance(self, B, T1, n, gen, AM=None, AV=None):
        nu = torch.zeros(B, T1, n, self.nuis_d)
        if not self.active:
            return nu
        s = math.sqrt(1 - self.rho ** 2)
        if self.drive == 'act':
            Tb = 20  # burn-in of random training-type clamps before the first frame
            bm, bv = sample_actions(B, Tb, n, gen)
            cur = AM * AV if AM is not None else torch.zeros(B, T1 - 1, n)
            u = torch.cat([bm * bv, cur], 1)  # u[t] drives frame t+1; frame Tb is the first observed one
            e = self._ar(B, Tb + T1, n, gen)
            x = self.nuis_std * e[:, 0]
            xs = [x]
            for t in range(Tb + T1 - 1):
                x = self.rho * x + (1 - self.rho) * self.kappa * u[:, t].unsqueeze(-1) * self.gain \
                    + s * self.nuis_std * e[:, t + 1]
                xs.append(x)
            return torch.stack(xs[Tb:], 1)
        e = self._ar(B, T1, n, gen)
        nu[:, 0] = e[:, 0]
        for t in range(1, T1):
            nu[:, t] = self.rho * nu[:, t - 1] + s * e[:, t]
        return nu * self.nuis_std

    def __call__(self, X, gen, nu=None, AM=None, AV=None):
        """X: (B, T1, n) states -> (B, T1, n, D) observations, also returns nuisance.
        AM, AV: (B, T1-1, n) actions between the frames (only used by drive='act')."""
        B, T1, n = X.shape
        phi = torch.tanh(X.unsqueeze(-1) * PHI_A + PHI_B)
        phi = phi + self.obs_noise * torch.randn(phi.shape, generator=gen)
        if nu is None:
            nu = self.nuisance(B, T1, n, gen, AM, AV)
        O = torch.cat([phi, nu], -1)
        if self.Q is not None:
            O = O @ self.Q
        return O, nu


def sample_actions(B, T, n, gen, p_act=0.8, vmax=2.0):
    """Training actions: at most one clamped node per step."""
    AM = torch.zeros(B, T, n)
    AV = torch.zeros(B, T, n)
    act = (torch.rand(B, T, generator=gen) < p_act).float()
    node = torch.randint(0, n, (B, T), generator=gen)
    val = (torch.rand(B, T, generator=gen) * 2 - 1) * vmax
    AM.scatter_(2, node.unsqueeze(-1), act.unsqueeze(-1))
    AV.scatter_(2, node.unsqueeze(-1), (val * act).unsqueeze(-1))
    return AM, AV


def build_dataset(G, K, T, n, deg, obs, seed, fam='A', topo='er', sigma=0.05, cf_H=0):
    """cf_H > 0 adds counterfactual branches (for the Do-JEPA-style baseline): from
    every state X[:, t] the system is re-run for cf_H steps without actions, with
    the same process noise and the same nuisance as the factual trajectory."""
    gen = torch.Generator().manual_seed(seed)
    W = rand_graphs(G, n, deg, gen, topo)
    n = W.shape[-1]
    Wf = W.repeat_interleave(K, 0)
    B = G * K
    s0 = burn_in(Wf, B, n, gen, fam)
    AM, AV = sample_actions(B, T, n, gen)
    eps = sigma * torch.randn(B, T, n, generator=gen)
    X = simulate(Wf, s0, AM, AV, sigma, fam, gen, eps=eps)
    O, NU = obs(X, gen, AM=AM, AV=AV)
    D = dict(W=W, gidx=torch.arange(G).repeat_interleave(K), X=X, O=O, NU=NU, AM=AM, AV=AV, fam=fam, n=n)
    if cf_H > 0:
        Ocf = []
        z = torch.zeros(B, cf_H, n)
        for t in range(T - cf_H + 1):
            Xc = simulate(Wf, X[:, t], z, z, 0.0, fam, eps=eps[:, t:t + cf_H])
            Oc, _ = obs(Xc, gen, nu=NU[:, t:t + cf_H + 1])
            Ocf.append(Oc)
        D['Ocf'] = torch.stack(Ocf, 1)  # (B, T - cf_H + 1, cf_H + 1, n, D)
    return D
