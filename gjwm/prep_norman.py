"""Preprocess the Norman et al. (2019) CRISPRa Perturb-seq screen (scPerturb h5ad).

Outputs an .npz with: genes, condition names, condition-mean log-expression,
control std, per-condition cell samples (for single-cell training), a
co-expression kNN graph and a GO-Jaccard graph built as in GEARS.

usage: python -m gjwm.prep_norman H5AD GAF.gz OUT.npz
"""
import gzip
import sys
import numpy as np
import h5py
import scipy.sparse as sp


def _read_str(ds):
    a = ds[()]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])


def read_obs_col(f, col):
    g = f['obs']
    if isinstance(g[col], h5py.Group):  # anndata >= 0.8 categorical
        cats = _read_str(g[col]['categories'])
        codes = g[col]['codes'][()]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], 'nan')
    if '__categories' in g and col in g['__categories']:
        cats = _read_str(g['__categories'][col])
        codes = g[col][()]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], 'nan')
    return _read_str(g[col])


def read_X(f):
    X = f['X']
    if isinstance(X, h5py.Group):
        shape = tuple(X.attrs['shape']) if 'shape' in X.attrs else tuple(X.attrs['h5sparse_shape'])
        enc = X.attrs.get('encoding-type', 'csr_matrix')
        enc = enc.decode() if isinstance(enc, bytes) else enc
        M = (sp.csr_matrix if 'csr' in enc else sp.csc_matrix)((X['data'][()], X['indices'][()], X['indptr'][()]), shape=shape)
        return M.tocsr()
    return sp.csr_matrix(X[()])


def var_names(f):
    g = f['var']
    idx = g.attrs.get('_index', '_index')
    idx = idx.decode() if isinstance(idx, bytes) else idx
    return _read_str(g[idx])


def go_sets(gaf, genes):
    want = set(genes)
    sets = {g: set() for g in genes}
    with gzip.open(gaf, 'rt') as fh:
        for line in fh:
            if line.startswith('!'):
                continue
            p = line.split('\t')
            if len(p) > 4 and p[2] in want and 'NOT' not in p[3]:
                sets[p[2]].add(p[4])
    return sets


def go_graph(genes, sets, k=20, thr=0.1):
    """GEARS-style gene graph: Jaccard similarity of GO term sets, top-k neighbours above thr."""
    terms = sorted({t for s in sets.values() for t in s})
    ti = {t: i for i, t in enumerate(terms)}
    rows, cols = [], []
    for i, g in enumerate(genes):
        for t in sets[g]:
            rows.append(i)
            cols.append(ti[t])
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(genes), len(terms)))
    inter = (M @ M.T).toarray()
    sz = np.asarray(M.sum(1)).ravel()
    union = sz[:, None] + sz[None, :] - inter
    J = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    np.fill_diagonal(J, 0)
    A = np.zeros_like(J, dtype=np.float32)
    for i in range(len(genes)):
        nb = np.argsort(-J[i])[:k]
        nb = nb[J[i, nb] > thr]
        A[i, nb] = J[i, nb]
    A = np.maximum(A, A.T)
    d = A.sum(1)
    d[d == 0] = 1
    return (A / np.sqrt(d[:, None] * d[None, :])).astype(np.float32), int((sz > 0).sum())


def coexp_graph(Xc, k=8):
    C = np.corrcoef(Xc.T)
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0)
    A = np.zeros_like(C, dtype=np.float32)
    for i in range(C.shape[0]):
        nb = np.argsort(-np.abs(C[i]))[:k]
        A[i, nb] = C[i, nb]
    A = (A + A.T) / 2
    d = np.abs(A).sum(1)
    d[d == 0] = 1
    return (A / np.sqrt(d[:, None] * d[None, :])).astype(np.float32)


def main(h5, gaf, out, n_hvg=1000, min_cells=20, cells_per_cond=128, n_ctrl=4000, seed=0):
    rng = np.random.default_rng(seed)
    f = h5py.File(h5, 'r')
    print('obs columns', list(f['obs'].keys()))
    col = 'perturbation' if 'perturbation' in f['obs'] else [c for c in f['obs'].keys() if 'guide' in c or 'pert' in c][0]
    pert = read_obs_col(f, col)
    genes = var_names(f)
    X = read_X(f).astype(np.float32)
    print('X', X.shape, 'genes', len(genes), 'example perts', np.unique(pert)[:10])
    # normalise to 1e4 counts per cell, log1p
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(lib, 1)) @ X
    X.data = np.log1p(X.data)
    X = X.tocsr()
    # canonical condition names: control / single / A_B
    def canon(p):
        if p in ('control', 'ctrl', 'nan', ''):
            return 'control'
        parts = [q for q in p.replace('+', '_').split('_') if q not in ('ctrl', 'control', '')]
        return '_'.join(sorted(parts)) if parts else 'control'
    cond = np.array([canon(p) for p in pert])
    uc, cnt = np.unique(cond, return_counts=True)
    keep_c = set(uc[cnt >= min_cells])
    # gene selection: top variable genes + perturbed targets present
    mean = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    var = sq - mean ** 2
    hv = list(np.argsort(-var)[:n_hvg])
    gi = {g: i for i, g in enumerate(genes)}
    targets = sorted({q for c in keep_c if c != 'control' for q in c.split('_')})
    tg = [gi[t] for t in targets if t in gi]
    sel = sorted(set(hv) | set(tg))
    G = genes[sel]
    Xs = X[:, sel].toarray()
    # drop conditions whose targets are not measured
    conds = ['control'] + sorted(c for c in keep_c if c != 'control' and all(q in set(G) for q in c.split('_')))
    singles = {c for c in conds if c != 'control' and '_' not in c}
    conds = ['control'] + sorted(singles) + sorted(c for c in conds if '_' in c and all(q in singles for q in c.split('_')))
    means = np.stack([Xs[cond == c].mean(0) for c in conds]).astype(np.float32)
    ctrl_idx = np.where(cond == 'control')[0]
    ctrl_std = Xs[ctrl_idx].std(0).astype(np.float32)
    # cell samples
    cells, cell_cond = [], []
    for ci, c in enumerate(conds):
        idx = np.where(cond == c)[0]
        m = n_ctrl if c == 'control' else cells_per_cond
        idx = rng.choice(idx, size=min(m, len(idx)), replace=False)
        cells.append(Xs[idx])
        cell_cond.append(np.full(len(idx), ci))
    cells = np.concatenate(cells).astype(np.float16)
    cell_cond = np.concatenate(cell_cond)
    A_co = coexp_graph(Xs[ctrl_idx[:5000]])
    sets = go_sets(gaf, list(G))
    A_go, n_with_go = go_graph(list(G), sets)
    n_cells = {c: int((cond == c).sum()) for c in conds}
    print('genes', len(G), 'conds', len(conds), 'singles', len(singles), 'doubles', len(conds) - 1 - len(singles),
          'genes with GO', n_with_go, 'GO edges', int((A_go > 0).sum()), 'cells stored', len(cells))
    np.savez_compressed(out, genes=G, conds=np.array(conds), means=means, ctrl_std=ctrl_std, adj=A_co, adj_go=A_go,
                        cells=cells, cell_cond=cell_cond, n_cells=np.array([n_cells[c] for c in conds]))


if __name__ == '__main__':
    main(*sys.argv[1:4])
