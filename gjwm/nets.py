"""Real networks: the OpenFlights air-route network and MATPOWER power-grid cases.

Air: W[i, j] = log(1 + number of routes from airport j to airport i), directed.
Regions are taken from the airport's tz-database zone ("America/..." = Americas;
everything else = rest of world). Training uses connected 20-node subnetworks of
the 300 busiest airports of the Americas; tests use subnetworks of the 300
busiest airports elsewhere and the 100 busiest airports worldwide.

Grid: W[i, j] = clipped branch susceptance 1/|x_ij| (relative to the median),
undirected, for MATPOWER cases 118 (IEEE 118-bus), 89pegase (European
transmission) and 300 (IEEE 300-bus).

All weight matrices are divided by sqrt(mean in-degree) so that their scale is
comparable to the synthetic Erdos-Renyi graphs.
Data files are expected in $GJWM_NETS (default: ../data/nets relative to the
working directory); see scripts/get_data.sh.
"""
import csv
import math
import os
import re
from functools import lru_cache
import numpy as np

NET_DIR = os.environ.get('GJWM_NETS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'nets'))
AIR_TOPOS = ('air_am', 'air_row', 'air100')
GRID_TOPOS = ('grid118s', 'grid118', 'grid89', 'grid300')
REALW = AIR_TOPOS + GRID_TOPOS
FIXED = ('air100', 'grid118', 'grid89', 'grid300')


def _scale(W):
    A = (W != 0)
    d = max(1.0, A.sum(1).mean())
    return (W / math.sqrt(d)).astype(np.float32)


@lru_cache(None)
def air_network():
    ap = {}
    with open(os.path.join(NET_DIR, 'airports.dat'), encoding='utf-8') as f:
        for row in csv.reader(f):
            try:
                ap[int(row[0])] = row[11]
            except (ValueError, IndexError):
                continue
    cnt = {}
    with open(os.path.join(NET_DIR, 'routes.dat'), encoding='utf-8') as f:
        for row in csv.reader(f):
            try:
                s, d = int(row[3]), int(row[5])
            except (ValueError, IndexError):
                continue
            if s == d or s not in ap or d not in ap:
                continue
            cnt[(s, d)] = cnt.get((s, d), 0) + 1
    ids = sorted({a for e in cnt for a in e})
    ix = {a: i for i, a in enumerate(ids)}
    N = len(ids)
    W = np.zeros((N, N), np.float32)
    for (s, d), c in cnt.items():
        W[ix[d], ix[s]] = math.log1p(c)
    region = np.array([0 if ap[a].startswith('America/') else 1 for a in ids])
    deg = (W > 0).sum(0) + (W > 0).sum(1)
    return W, region, deg


def _parse_matpower(name):
    txt = open(os.path.join(NET_DIR, name + '.m')).read()

    def block(key):
        m = re.search(r'mpc\.%s\s*=\s*\[(.*?)\];' % key, txt, re.S)
        rows = []
        for line in m.group(1).split('\n'):
            line = line.split('%')[0].strip().rstrip(';')
            if line:
                rows.append([float(v) for v in line.split()])
        return np.array(rows)
    bus = block('bus')
    br = block('branch')
    ids = bus[:, 0].astype(int)
    ix = {b: i for i, b in enumerate(ids)}
    N = len(ids)
    B = np.zeros((N, N))
    for r in br:
        if r[10] == 0:  # out of service
            continue
        i, j = ix[int(r[0])], ix[int(r[1])]
        if i == j:
            continue
        b = 1.0 / max(abs(r[3]), 1e-4)
        B[i, j] += b
        B[j, i] += b
    med = np.median(B[B > 0])
    W = np.where(B > 0, np.clip(B / med, 0.2, 5.0), 0.0).astype(np.float32)
    return W


@lru_cache(None)
def grid_network(case):
    return _parse_matpower(case)


def _snowball(A, n, rng, pool):
    """Connected n-node subset grown by randomised BFS on the undirected graph A
    restricted to `pool` (boolean mask)."""
    U = ((A + A.T) > 0) & pool[None, :] & pool[:, None]
    cand = np.flatnonzero(pool & (U.sum(1) > 0))
    for _ in range(100):
        seed = rng.choice(cand)
        S = [seed]
        inS = np.zeros(len(A), bool)
        inS[seed] = True
        front = set(np.flatnonzero(U[seed]))
        while len(S) < n and front:
            v = rng.choice(sorted(front))
            S.append(v)
            inS[v] = True
            front |= set(np.flatnonzero(U[v]))
            front -= set(S)
        if len(S) == n:
            return np.array(S)
    raise RuntimeError('could not grow a connected subgraph')


def sample(topo, G, n, rng):
    """Returns a list of G weight matrices (numpy, float32)."""
    if topo in AIR_TOPOS:
        W, region, deg = air_network()
        if topo == 'air100':
            top = np.argsort(-deg)[:100]
            return [_scale(W[np.ix_(top, top)])] * G
        reg = 0 if topo == 'air_am' else 1
        idx = np.flatnonzero(region == reg)
        busiest = idx[np.argsort(-deg[idx])[:300]]
        pool = np.zeros(len(W), bool)
        pool[busiest] = True
        out = []
        for _ in range(G):
            S = _snowball(W, n, rng, pool)
            out.append(_scale(W[np.ix_(S, S)]))
        return out
    if topo == 'grid118s':
        W = grid_network('case118')
        pool = np.ones(len(W), bool)
        return [_scale(W[np.ix_(S, S)]) for S in (_snowball(W, n, rng, pool) for _ in range(G))]
    case = {'grid118': 'case118', 'grid89': 'case89pegase', 'grid300': 'case300'}[topo]
    return [_scale(grid_network(case))] * G
