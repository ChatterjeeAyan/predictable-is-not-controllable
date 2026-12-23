"""Numerical check of the linear analysis (Section 4 of the paper).

Observation x_t = [s_t ; nu_t] with independent stationary AR(1) components.
State components: r components, AR coefficient rho_s, plus an action term g * a_t
(a_t ~ N(0,1) iid, known to the predictor). Nuisance: m components with AR
coefficient rho_nu and std sigma_nu (larger than the state std).

Encoders with k latent dimensions:
  * whitened linear JEPA (exact): top-k eigenvectors of the per-component
    one-step predictability pi_i = R^2(x_{i,t+1} | x_t, a_t)
  * linear JEPA trained by gradient descent with SIGReg (finite lambda)
  * linear autoencoder = PCA: top-k variance directions (Eckart-Young)
Reported: share of the encoded subspace lying in nuisance coordinates
(nuisance R^2 of a linear readout from z), and state R^2.
"""
import json
import sys
import numpy as np
import torch

from .models import sigreg


def simulate(T, r, m, rho_s, g, rho_nu, sig_nu, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((T, r))
    s = np.zeros((T, r))
    nu = np.zeros((T, m))
    es = np.sqrt(max(1e-9, 1 - rho_s ** 2 - g ** 2))
    en = np.sqrt(1 - rho_nu ** 2)
    s[0] = rng.standard_normal(r)
    nu[0] = rng.standard_normal(m)
    for t in range(1, T):
        s[t] = rho_s * s[t - 1] + g * a[t - 1] + es * rng.standard_normal(r)
        nu[t] = rho_nu * nu[t - 1] + en * rng.standard_normal(m)
    X = np.concatenate([s, sig_nu * nu], 1)
    return X, a


def r2(Z, Y):
    Zc = np.c_[np.ones(len(Z)), Z]
    B = np.linalg.lstsq(Zc, Y, rcond=None)[0]
    return 1 - ((Zc @ B - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()


def train_linear_jepa(X, A, k, lam, steps=3000, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    A = torch.tensor(A, dtype=torch.float32)
    D = X.shape[1]
    E = torch.nn.Parameter(0.3 * torch.randn(D, k))
    P = torch.nn.Parameter(torch.zeros(k, k))
    Bm = torch.nn.Parameter(torch.zeros(A.shape[1], k))
    opt = torch.optim.Adam([E, P, Bm], lr=lr)
    for it in range(steps):
        idx = torch.randint(0, len(X) - 1, (512,))
        z0 = X[idx] @ E
        z1 = X[idx + 1] @ E
        pred = z0 + z0 @ P + A[idx] @ Bm
        L = ((pred - z1) ** 2).sum(1).mean() + lam * sigreg(torch.cat([z0, z1]), M=64)
        opt.zero_grad()
        L.backward()
        opt.step()
    return E.detach().numpy()


def main(out='results/linear_theory.json'):
    r, m, rho_s, g, sig_nu = 2, 4, 0.7, 0.5, 2.0
    T = 20000
    res = []
    for rho_nu in (0.0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.99):
        X, A = simulate(T, r, m, rho_s, g, rho_nu, sig_nu, seed=0)
        S, NU = X[:, :r], X[:, r:]
        # whitened coordinates (components are independent, so per-coordinate scaling whitens)
        Xw = (X - X.mean(0)) / X.std(0)
        # one-step predictability of each whitened coordinate given (x_t, a_t)
        pi = np.array([r2(np.c_[Xw[:-1], A[:-1]], Xw[1:, i]) for i in range(X.shape[1])])
        for k in (2, 4):
            top = np.argsort(-pi)[:k]
            Zj = Xw[:, top]
            # PCA on raw (unwhitened) observations = optimal linear autoencoder with k-dim bottleneck
            Xc = X - X.mean(0)
            U, sv, Vt = np.linalg.svd(Xc[:5000], full_matrices=False)
            Zp = Xc @ Vt[:k].T
            row = dict(rho_nu=rho_nu, k=k, pi_state=float(pi[:r].mean()), pi_nuis=float(pi[r:].mean()),
                       jepa_exact_nuis_r2=float(r2(Zj, NU)), jepa_exact_state_r2=float(r2(Zj, S)),
                       pca_nuis_r2=float(r2(Zp, NU)), pca_state_r2=float(r2(Zp, S)))
            for lam in (1.0, 10.0):
                E = train_linear_jepa(X, A, k, lam, seed=k)
                Z = X @ E
                row['jepa_sgd_l%g_nuis_r2' % lam] = float(r2(Z, NU))
                row['jepa_sgd_l%g_state_r2' % lam] = float(r2(Z, S))
            res.append(row)
            print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    json.dump(res, open(out, 'w'), indent=1)




# ----------------------------------------------------------------------------
# Proposition 3: inverse dynamics in the linear model
# ----------------------------------------------------------------------------
def simulate_coords(T, spec, seed):
    """spec: list of (rho, g, drives) per coordinate; `drives` is the index of the action
    channel that drives it (or None). Coordinates are unit-variance AR(1) processes
    x_{t+1} = rho x_t + g a_{j,t} + e. Returns X (T, D) and A (T, p)."""
    rng = np.random.default_rng(seed)
    p = 1 + max([d for _, _, d in spec if d is not None] + [-1])
    A = rng.standard_normal((T, p))
    X = np.zeros((T, len(spec)))
    X[0] = rng.standard_normal(len(spec))
    for i, (rho, g, d) in enumerate(spec):
        es = np.sqrt(1 - rho ** 2 - (g ** 2 if d is not None else 0.0))
        for t in range(1, T):
            X[t, i] = rho * X[t - 1, i] + (g * A[t - 1, d] if d is not None else 0.0) + es * rng.standard_normal()
    return X, A


def scores(spec, mu):
    out = []
    for rho, g, d in spec:
        g2 = g ** 2 if d is not None else 0.0
        out.append(rho ** 2 + g2 + mu * g2 / (1 - rho ** 2))
    return np.array(out)


def pair_objective(w, rho_s, g_s, rho_o, g_o, mu):
    """Proposition 3. A one-dimensional whitened code u = sqrt(w) e_s + sqrt(1-w) e_o mixing a state
    coordinate (rho_s, action gain g_s) with another coordinate (rho_o, gain g_o on its own action
    channel). Returns the predictable share the code captures, f(w) = r^2 + a (1 + mu / (1 - r^2)),
    with r = w rho_s + (1 - w) rho_o and a = w g_s^2 + (1 - w) g_o^2; the loss is p(mu) + 1 - f(w)."""
    r = w * rho_s + (1 - w) * rho_o
    a = w * g_s ** 2 + (1 - w) * g_o ** 2
    return r ** 2 + a * (1 + mu / (1 - r ** 2))


def pair_optimum(rho_s, g_s, rho_o, g_o, mu, n=20001):
    """Exact maximiser w* of pair_objective over [0, 1]; w* is the state R^2 of the optimal code."""
    w = np.linspace(0, 1, n)
    return float(w[np.argmax(pair_objective(w, rho_s, g_s, rho_o, g_o, mu))])


def train_linear_jepa_id(X, A, k, lam, mu, steps=3000, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    A = torch.tensor(A, dtype=torch.float32)
    D, p = X.shape[1], A.shape[1]
    E = torch.nn.Parameter(0.3 * torch.randn(D, k))
    P = torch.nn.Parameter(torch.zeros(k, k))
    Bm = torch.nn.Parameter(torch.zeros(p, k))
    Cid = torch.nn.Parameter(torch.zeros(2 * k, p))
    opt = torch.optim.Adam([E, P, Bm, Cid], lr=lr)
    for it in range(steps):
        idx = torch.randint(0, len(X) - 1, (512,))
        z0 = X[idx] @ E
        z1 = X[idx + 1] @ E
        pred = z0 + z0 @ P + A[idx] @ Bm
        L = ((pred - z1) ** 2).sum(1).mean() + lam * sigreg(torch.cat([z0, z1]), M=64)
        if mu > 0:
            L = L + mu * ((torch.cat([z0, z1], 1) @ Cid - A[idx]) ** 2).sum(1).mean()
        opt.zero_grad()
        L.backward()
        opt.step()
    return E.detach().numpy()


def main_id(out='results/linear_theory_id.json'):
    """Two state coordinates (rho 0.7, driven by actions with g 0.5: pi = 0.74, kappa = 0.49) and
    (a) two slow nuisance coordinates with rho_nu in a grid, or (b) two controllable distractor
    coordinates (rho 0.95, g 0.3, driven by their own action channels: pi = 0.99, kappa = 0.92).
    Code size k = 2. Theory: keep the k coordinates with the largest pi + mu * kappa."""
    T, k, lam = 20000, 2, 10.0
    res = []
    for case in ('nuisance', 'controllable'):
        rhos = (0.8, 0.9, 0.95, 0.99) if case == 'nuisance' else (0.95,)
        for rho_nu in rhos:
            if case == 'nuisance':
                spec = [(0.7, 0.5, 0), (0.7, 0.5, 1), (rho_nu, 0.0, None), (rho_nu, 0.0, None)]
            else:
                spec = [(0.7, 0.5, 0), (0.7, 0.5, 1), (0.95, 0.3, 2), (0.95, 0.3, 3)]
            X, A = simulate_coords(T, spec, seed=1)
            Xw = (X - X.mean(0)) / X.std(0)
            S, NU = Xw[:, :2], Xw[:, 2:]
            for mu in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
                sc = scores(spec, mu)
                top = np.argsort(-sc)[:k]
                Zt = Xw[:, top]
                wst = pair_optimum(spec[0][0], spec[0][1], spec[2][0], spec[2][1], mu)
                row = dict(case=case, rho_nu=rho_nu, mu=mu, score_state=float(sc[0]), score_other=float(sc[2]),
                           theory_state_r2=float(r2(Zt, S)), theory_other_r2=float(r2(Zt, NU)),
                           exact_state_r2=wst, exact_other_r2=1 - wst)
                for seed in (0, 1, 2):
                    E = train_linear_jepa_id(Xw, A, k, lam, mu, seed=seed)
                    Z = Xw @ E
                    row['sgd%d_state_r2' % seed] = float(r2(Z, S))
                    row['sgd%d_other_r2' % seed] = float(r2(Z, NU))
                res.append(row)
                print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'id':
        main_id(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
