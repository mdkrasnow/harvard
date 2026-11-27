"""Exact 4×4 Sudoku combinatorics, symmetry, data pools and evaluation pairs.

Boards are int8 arrays of 16 cells (row-major), 0 = blank. S(b) is the set of the 288 grids
consistent with b, stored as a packed 288-bit vector; solvedness u(b) = log(288/|S(b)|).
"""
import io
import itertools
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
P5 = 5**np.arange(16, dtype=np.int64)  # board <-> base-5 integer code
_rows = list(itertools.permutations(range(1, 5)))
G = np.array([np.ravel(g) for g in itertools.product(_rows, repeat=4)
              if all(len(set(col)) == 4 for col in zip(*g))
              and all(len({g[r+i][c+j] for i in (0, 1) for j in (0, 1)}) == 4 for r in (0, 2) for c in (0, 2))])
assert len(G) == 288
# M[cell, digit] = packed indicator of grids agreeing with that assignment; digit 0 = all grids.
M = np.stack([np.stack([np.packbits(np.ones(288, bool) if d == 0 else G[:, c] == d) for d in range(5)])
              for c in range(16)])
ATTAINABLE = np.log(288/np.arange(1, 289))  # every value u can take


def popcount(packed):
    return np.unpackbits(packed, axis=-1).sum(-1)


def completions(B):
    return np.concatenate([np.bitwise_and.reduce(M[np.arange(16), b], axis=1)
                           for b in np.array_split(B, max(1, len(B)//65536))])


def decode(codes):
    return ((np.asarray(codes)[:, None]//P5) % 5).astype(np.int8)


def solvedness(B):
    n = popcount(completions(B))
    assert (n > 0).all(), 'inconsistent board'
    return np.log(288/n)


def sample(rng, n, ks):
    """S1 sampler: a uniform grid, a uniform clue count k in ks, k uniform cells kept."""
    g = G[rng.integers(288, size=n)]
    k = rng.choice(np.array(ks), n)
    return np.where(rng.random((n, 16)).argsort(1) < k[:, None], g, 0).astype(np.int8)


def onehot(B):
    """(N, 5, 4, 4) float32: channel = digit (0 = blank), spatial = the 4×4 grid."""
    return np.eye(5, dtype=np.float32)[B].reshape(len(B), 4, 4, 5).transpose(0, 3, 1, 2)


# ---- Symmetry group (order 3072 = 128 geometric × 24 digit relabelings) -------------------
_line = [p for p in itertools.permutations(range(4))
         if {p[0], p[1]} in ({0, 1}, {2, 3}) and {p[2], p[3]} in ({0, 1}, {2, 3})]
GEO = np.unique(np.array([np.array([[(c[j]*4+r[i]) if t else (r[i]*4+c[j]) for j in range(4)] for i in range(4)]).ravel()
                          for r in _line for c in _line for t in (0, 1)]), axis=0)
DIG = np.array([(0,)+p for p in itertools.permutations(range(1, 5))])
assert len(GEO)*len(DIG) == 3072


def orbit_id(B):
    """Canonical orbit representative: the minimum code over all 3072 symmetries."""
    best = np.full(len(B), np.iinfo(np.int64).max)
    for perm in GEO:
        X = B[:, perm]
        for d in DIG:
            best = np.minimum(best, d[X] @ P5)
    return best


assert len(np.unique(orbit_id(G.astype(np.int8)))) == 2  # the 288 grids form orbits of 96 and 192


# ---- Orbit-disjoint pools (the dev-diagnostic protocol; deterministic) --------------------
def pools(exclude_codes=()):
    """Dev sets R1 (k 6–10), R2 (k 4–10), sparse (k 3–5), orbit-disjoint from the training pool.

    20% of orbits per clue count go to dev; k = 3 is all dev. The training pool (k 4–10) drops
    boards whose codes are in exclude_codes (evaluation-pair boards)."""
    rng = np.random.default_rng(30001)
    pool = np.unique(np.concatenate([sample(rng, 60000, [k]) for k in range(3, 11)]), axis=0)
    oid, kc = orbit_id(pool), (pool > 0).sum(1)
    orbits = np.unique(oid)
    dev_orbits = orbits[np.random.default_rng(30002).random(len(orbits)) < 0.2]
    is_dev = np.isin(oid, dev_orbits) | (kc == 3)
    excluded = np.isin(pool @ P5, np.asarray(exclude_codes, np.int64))

    def draw(ks, n, dev, seed):
        idx = np.flatnonzero(np.isin(kc, list(ks)) & (is_dev == dev) & (dev | ~excluded))
        r = np.random.default_rng(seed)
        per_k = [r.permutation(idx[kc[idx] == k])[:n//len(ks)+1] for k in ks]
        out = np.concatenate(per_k)
        out = out[r.permutation(len(out))][:n]
        assert len(out) == n, (ks, n)
        return pool[out]

    dev = {'R1-dev': draw(range(6, 11), 4000, True, 30003), 'R2-dev': draw(range(4, 11), 4000, True, 30004),
           'sparse-dev': draw(range(3, 6), 2000, True, 30005)}
    train = draw(range(4, 11), 64000, False, 30011)
    assert not np.isin(orbit_id(train), orbit_id(np.concatenate(list(dev.values())))).any()
    return train, dev


def big_pool(n, seed, dev, exclude_codes):
    """§41 training pool: n i.i.d. S1-sampler draws (k 4–10, NOT deduplicated, so the pool keeps the
    sampler law), conditioned on lying outside every orbit of the dev boards and outside exclude_codes
    (evaluation-pair endpoints)."""
    rng, bad_orbits = np.random.default_rng(seed), np.unique(orbit_id(np.concatenate(list(dev.values()))))
    exclude, out, have = np.asarray(exclude_codes, np.int64), [], 0
    while have < n:
        B = sample(rng, n, range(4, 11))
        codes = B @ P5
        uniq, inv = np.unique(codes, return_inverse=True)
        ok = ~np.isin(orbit_id(decode(uniq)), bad_orbits) & ~np.isin(uniq, exclude)  # orbit_id once per distinct board
        B = B[ok[inv]]
        out.append(B)
        have += len(B)
    pool = np.concatenate(out)[:n]
    assert not np.isin(pool @ P5, exclude).any()
    return pool


# ---- S2 evaluation pairs (equal clue count, shared completion), from git history ----------
S2_COMMIT, S2_PATH = 'c0ce5a9', 'senior/thesis/experiments/sudoku/s2-distances.npz'


def fresh_pairs(seed, exclude_codes, n_anchors=300, partners=8, swaps=(1, 2, 3)):
    """Pairs by S2's construction (c0ce5a9 s2.py): per split, anchors with `partners` partners
    reached by 1–3 clue-count-preserving swaps, compatible clues, shared completion. No endpoint
    code is in exclude_codes."""
    rng, exclude = np.random.default_rng(seed), set(np.asarray(exclude_codes, np.int64).tolist())
    consistent = lambda b: popcount(completions(b[None]))[0] > 0

    def swap(b):  # erase one clue, add one consistent clue in a blank cell
        b = b.copy()
        b[rng.choice(np.flatnonzero(b))] = 0
        while True:
            c, d = rng.integers(16), rng.integers(1, 5)
            if b[c] == 0:
                t = b.copy()
                t[c] = d
                if consistent(t):
                    return t

    out = []
    for s, ks in (('id', range(6, 11)), ('shift', range(3, 6))):
        pool = np.unique(sample(rng, 6*n_anchors, ks) @ P5)
        pool = rng.permutation(pool[~np.isin(pool, list(exclude))])
        used = 0
        for code in pool:
            a, found = decode(np.array([code]))[0], set()
            for _ in range(60):
                if len(found) == partners:
                    break
                b = a
                for _ in range(rng.choice(swaps)):
                    b = swap(b)
                if ((b != a).any() and not ((a > 0) & (b > 0) & (a != b)).any()
                        and consistent(np.where(a > 0, a, b)) and int(b @ P5) not in exclude):
                    found.add(int(b @ P5))
            if len(found) == partners:
                out += [(s, f'{s}{used}', a, decode(np.array([p]))[0]) for p in sorted(found)]
                used += 1
            if used == n_anchors:
                break
        assert used == n_anchors, (s, used)
    A, B = np.array([p[2] for p in out]), np.array([p[3] for p in out])
    assert ((A > 0).sum(1) == (B > 0).sum(1)).all() and (popcount(completions(A) & completions(B)) > 0).all()
    assert not np.isin(np.r_[A @ P5, B @ P5], list(exclude)).any()
    return dict(A=A, B=B, split=np.array([p[0] for p in out]), anchor_id=np.array([p[1] for p in out]))


def s2_pairs():
    """The exact S2 pairs and stored S2 distances (commit c0ce5a9), loaded from git."""
    blob = subprocess.run(['git', 'show', f'{S2_COMMIT}:{S2_PATH}'], cwd=HERE, check=True, capture_output=True).stdout
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        pairs = {k: z[k] for k in z.files}
    assert (pairs['k'] == (pairs['A'] > 0).sum(1)).all() and (pairs['k'] == (pairs['B'] > 0).sum(1)).all()
    assert (popcount(completions(pairs['A']) & completions(pairs['B'])) > 0).all()
    return pairs
