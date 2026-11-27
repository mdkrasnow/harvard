"""The landscape instrument (spec §39–§40).

For a pair (a, b), d_β is the shortest path between them in the subgraph of consistent boards
built only from a's and b's clues, with edge cost exp(β(Ê_u + Ê_v)/2), where Ê is the energy
standardized over all boards any pair can visit. The score L is the pair-weighted mean, over
(k, h) strata, of the partial Spearman ρ(d_β, d_C | label difference), with an anchor-cluster
bootstrap. For S2 pairs (equal k, shared completion), every pair subgraph is the full Boolean
lattice on a ∪ b, so any energy depending only on clue count scores exactly 0.
"""
import multiprocessing as mp

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import cg
from scipy.stats import norm, rankdata

from sudoku import M, P5, decode, solvedness

BETA, MIN_STRATUM = 1.0, 20


def subgraph(b, c):
    """Consistent boards over the assignments of b ∪ c: codes, edges (src < dst by inclusion),
    endpoint indices, global edge keys, and the lattice size 2^|U|."""
    U = sorted({(i, int(b[i])) for i in range(16) if b[i]} | {(i, int(c[i])) for i in range(16) if c[i]})
    n = 1 << len(U)
    S, code = np.empty((n, 36), np.uint8), np.zeros(n, np.int64)
    S[0] = 255
    for i, (cell, d) in enumerate(U):  # subset DP: S[s | bit i] = S[s] & M[assignment i]
        lo = 1 << i
        S[lo:2*lo] = S[:lo] & M[cell, d]
        code[lo:2*lo] = code[:lo]+d*P5[cell]
    nodes = np.flatnonzero(S.any(1))
    inverse = np.full(n, -1)
    inverse[nodes] = np.arange(len(nodes))
    src, dst, keys = [], [], []
    for i, (cell, d) in enumerate(U):
        nbr = nodes ^ (1 << i)
        keep = (nbr > nodes) & (inverse[nbr] >= 0)
        src.append(inverse[nodes[keep]])
        dst.append(inverse[nbr[keep]])
        keys.append(code[nodes[keep]]*80+cell*5+d)
    mask = lambda x: sum(1 << i for i, (cell, d) in enumerate(U) if x[cell] == d)
    return (code[nodes], np.concatenate(src), np.concatenate(dst), inverse[mask(b)], inverse[mask(c)],
            np.concatenate(keys), n)


class Pairs:
    """Pairs plus their union graph (every board and edge any pair subgraph uses)."""

    def __init__(self, A, B, split, anchor_id, full_lattice=True):
        self.A, self.B, self.split, self.anchor_id = A, B, split, anchor_id
        SA, SB = (np.bitwise_and.reduce(M[np.arange(16), X], axis=1) for X in (A, B))
        pc = lambda v: np.unpackbits(v, axis=-1).sum(-1)
        self.d_c = 1-pc(SA & SB)/pc(SA | SB)
        self.h = (A != B).sum(1)+((A != B) & (A > 0) & (B > 0)).sum(1)
        self.k = (A > 0).sum(1)
        self.label_diff = np.abs(solvedness(A)-solvedness(B))
        self.stratum = self.k*100+self.h
        needed, keys = [], []
        for a, b in zip(A, B):
            g = subgraph(a, b)
            assert not full_lattice or len(g[0]) == g[6], 'pair subgraph is not the full Boolean lattice'
            needed.append(g[0])
            keys.append(g[5])
        self.needed, self.edge_keys = np.unique(np.concatenate(needed)), np.unique(np.concatenate(keys))
        self.boards = decode(self.needed)
        small = self.edge_keys//80
        cell, digit = (self.edge_keys % 80)//5, self.edge_keys % 5
        self.edge_u = np.searchsorted(self.needed, small)
        self.edge_v = np.searchsorted(self.needed, small+digit*P5[cell])
        assert (self.needed[self.edge_v] == small+digit*P5[cell]).all()

    def distances(self, energies, processes=7):
        """d_β for each energy (raw values on self.needed), standardized as in S1/S2. (E, pairs)."""
        global _Z, _PAIRS
        _Z = np.stack([(e-e.mean())/e.std() for e in energies])
        _PAIRS = self
        with mp.get_context('fork').Pool(processes) as p:
            return np.stack(p.map(_pair_distances, range(len(self.A)), chunksize=8), 1)

    def hodge(self, work):
        """HodgeRank potential φ = argmin |Dφ − W| on the union graph, and the non-gradient fraction.
        work[e] = −∫ F·dx along edge e (from the smaller board to the larger)."""
        m, n = len(work), len(self.needed)
        D = csr_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[self.edge_u, self.edge_v])),
                       shape=(m, n))
        phi, info = cg((D.T @ D).tocsr(), D.T @ work, rtol=1e-10, maxiter=20000)
        assert info == 0, info
        return phi-phi.mean(), float(np.linalg.norm(work-D @ phi)/np.linalg.norm(work))

    def score(self, distances, n_boot=1000, seed=20261119_4, processes=7):
        """L per split for each row of distances: point estimate and bootstrap replicates."""
        global _D, _REPS, _PAIRS
        _D, _PAIRS = distances, self
        boot, _REPS = np.random.default_rng(seed), {}
        for s in np.unique(self.split):
            groups = [np.flatnonzero(self.anchor_id == a) for a in np.unique(self.anchor_id[self.split == s])]
            _REPS[s] = [np.concatenate(groups)]+[np.concatenate([groups[g] for g in boot.integers(len(groups), size=len(groups))])
                                                for _ in range(n_boot)]
        jobs = [(j, s) for s in _REPS for j in range(len(distances))]
        with mp.get_context('fork').Pool(processes) as p:
            out = p.map(_score_job, jobs, chunksize=4)
        return {s: np.array([o for (j, ss), o in zip(jobs, out) if ss == s]) for s in _REPS}  # (E, 1+n_boot)


def _pair_distances(k):
    codes, src, dst, s, t, _, _ = subgraph(_PAIRS.A[k], _PAIRS.B[k])
    idx = np.searchsorted(_PAIRS.needed, codes)
    out = np.empty(len(_Z))
    for j, z in enumerate(_Z):
        e = z[idx]
        w = np.exp(BETA*(e[src]+e[dst])/2)
        out[j] = dijkstra(csr_matrix((w, (src, dst)), shape=(len(codes),)*2), directed=False, indices=s)[t]
    return out


def partial_rho(x, y, z):
    """Spearman(x, y | z): Pearson correlation of rank residuals after regressing on rank(z)."""
    Zm = np.c_[np.ones(len(z)), rankdata(z)]
    res = lambda v: (r := rankdata(v))-Zm @ np.linalg.lstsq(Zm, r, rcond=None)[0]
    rx, ry = res(x), res(y)
    return float(rx @ ry/np.sqrt((rx @ rx)*(ry @ ry))) if rx.any() and ry.any() else np.nan


def stratified_rho(P, d, idx):
    """Pair-weighted mean over (k, h) strata; a stratum where d is constant contributes 0."""
    num = den = 0.
    for v in np.unique(P.stratum[idx]):
        m = idx[P.stratum[idx] == v]
        if len(m) >= MIN_STRATUM and np.ptp(P.d_c[m]) > 0:
            r = partial_rho(d[m], P.d_c[m], P.label_diff[m]) if np.ptp(d[m]) > 1e-9*np.abs(d[m]).max() else 0.
            if np.isfinite(r):
                num += len(m)*r
                den += len(m)
    return num/den if den else np.nan


def _score_job(job):
    j, s = job
    return [stratified_rho(_PAIRS, _D[j], r) for r in _REPS[s]]


def paired_z(a, b):
    """Paired-bootstrap z and two-sided p for L_a − L_b (rows: point estimate, then replicates)."""
    diff = a-b
    sd = np.nanstd(diff[1:])
    z = float(diff[0]/sd) if sd > 0 else 0.
    return float(diff[0]), z, float(2*norm.sf(abs(z)))


def noisy_oracle(P, u, sigmas, seeds=(0, 1, 2)):
    """Reference curve for "landscape explained by fit" (§41): E = −u + σ·sd(u)·ε, ε i.i.d. N(0, 1) per
    board, so the errors carry no relational structure. u: solvedness on P.needed. Returns rows of
    (sigma, seed, R² on ID endpoint boards, L per split)."""
    ends = np.union1d(P.A[P.split == 'id'] @ P5, P.B[P.split == 'id'] @ P5)
    idx = np.searchsorted(P.needed, ends)
    assert (P.needed[idx] == ends).all()
    energies, rows = [], []
    for s in sigmas:
        for seed in seeds:
            e = -u+s*u.std()*np.random.default_rng(seed).standard_normal(len(u))
            uh, ut = -e[idx], u[idx]
            rows.append(dict(sigma=float(s), seed=seed, r2_id=float(1-np.sum((uh-ut)**2)/np.sum((ut-ut.mean())**2))))
            energies.append(e)
    L = P.score(P.distances(energies), n_boot=0)
    for j, r in enumerate(rows):
        r.update({f'L_{s}': float(L[s][j, 0]) for s in L})
    return rows


def holm(pvalues, alpha=0.05):
    reject, alive = np.zeros(len(pvalues), bool), True
    for rank, i in enumerate(np.argsort(pvalues)):
        alive = alive and pvalues[i] <= alpha/(len(pvalues)-rank)
        reject[i] = alive
    return reject


if __name__ == '__main__':  # self-check: reproduce S2's stored oracle distances and score exactly
    import sudoku
    s2 = sudoku.s2_pairs()
    P = Pairs(s2['A'], s2['B'], s2['split'], s2['anchor_id'])
    assert np.allclose(P.d_c, s2['d_c']) and (P.h == s2['h']).all() and np.allclose(P.label_diff, s2['label_diff'])
    k = (P.boards > 0).sum(1).astype(float)
    D = P.distances([-solvedness(P.boards), -k])
    names = list(s2['names'])
    assert np.allclose(D[0], s2['D'][names.index('oracle')], rtol=1e-9, atol=0), 'oracle distances differ from S2'
    L = P.score(D, n_boot=0)
    assert abs(L['id'][0, 0]-0.34354638920977937) < 1e-9 and L['id'][1, 0] == 0 and L['shift'][1, 0] == 0
    print(f"PASS: {len(P.A)} S2 pairs, {len(P.needed)} boards; oracle distances and L (ID {L['id'][0, 0]:.4f}) reproduce S2; clue count scores 0.")
