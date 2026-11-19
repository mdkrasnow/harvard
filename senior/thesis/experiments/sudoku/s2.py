"""S2 (spec §39): clue-count-invariant landscape test on fresh pairs.

Pairs have equal clue count and a shared completion (J > 0), so each pair subgraph is the full
Boolean lattice on a ∪ b and any energy that depends only on clue count scores exactly 0 within
(k, h) strata (asserted). Writes s2-results.json and s2-distances.npz; `--smoke` writes nothing.
Instrument pieces (subgraph, geodesic weights, partial_rho, hodge) are as in s1.py / s1b.py.
"""
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import cg
from scipy.stats import norm, rankdata, spearmanr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM, protein_loss

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
SMOKE = '--smoke' in sys.argv
DEST, DIST = HERE/'s2-results.json', HERE/'s2-distances.npz'
if not SMOKE:
    assert not DEST.exists() and not DIST.exists(), 'Refusing to overwrite S2 evidence.'
BETA, MIN_STRATUM, N_BOOT = 1.0, (5 if SMOKE else 20), (50 if SMOKE else 1000)
N_ANCHORS, PARTNERS, SWAPS = (20 if SMOKE else 300), 8, (1, 2, 3)
SPLITS = {'id': range(6, 11), 'shift': range(3, 6)}
SIZES, KINDS, WIDTH, SEEDS = ((300,) if SMOKE else (4000, 16000, 64000)), ('mlp', 'direct', 'dot'), (32 if SMOKE else 512), ((0, 1) if SMOKE else (0, 1, 2))
STEPS, CHECKPOINTS, LR, BATCH = (60, (20, 60), 1e-3, 64) if SMOKE else (10000, (1000, 3000, 10000), 1e-3, 256)
INIT_KINDS, INIT_SEEDS, NONE_SEEDS, NONE_WIDTH = ('direct', 'dot', 'l2', 'mlp'), range(2 if SMOKE else 5), range(1 if SMOKE else 3), (32 if SMOKE else 128)
P5 = 5**np.arange(16, dtype=np.int64)
t0 = time.time()
log = lambda *a: print(*a, f'[{time.time()-t0:.0f}s]', flush=True)

# ---- Exact combinatorics -------------------------------------------------------------
rows = list(itertools.permutations(range(1, 5)))
G = np.array([np.ravel(g) for g in itertools.product(rows, repeat=4)
              if all(len(set(col)) == 4 for col in zip(*g))
              and all(len({g[r+i][c+j] for i in (0, 1) for j in (0, 1)}) == 4 for r in (0, 2) for c in (0, 2))])
assert len(G) == 288
M = np.stack([np.stack([np.packbits(np.ones(288, bool) if d == 0 else G[:, c] == d) for d in range(5)])
              for c in range(16)])
popcount = lambda packed: np.unpackbits(packed, axis=-1).sum(-1)
completions = lambda B: np.concatenate([np.bitwise_and.reduce(M[np.arange(16), b], axis=1)
                                        for b in np.array_split(B, max(1, len(B)//65536))])
decode = lambda codes: ((codes[:, None]//P5) % 5).astype(np.int8)
onehot = lambda B: torch.tensor(np.eye(5, dtype=np.float32)[B].reshape(len(B), 80))


def solvedness(B):
    n = popcount(completions(B))
    assert (n > 0).all()
    return np.log(288/n)


def sample(rng, n, ks):
    g = G[rng.integers(288, size=n)]
    k = rng.choice(np.array(ks), n)
    return np.where(rng.random((n, 16)).argsort(1) < k[:, None], g, 0).astype(np.int8)


consistent = lambda b: popcount(completions(b[None]))[0] > 0

# ---- Fresh pairs: equal k, J > 0 ------------------------------------------------------
with np.load(HERE/'s1-results.npz', allow_pickle=False) as saved:
    s1_codes = np.union1d(saved['pairs/anchor'] @ P5, saved['pairs/partner'] @ P5)
rng = np.random.default_rng(20261119_2)


def swap(b):
    """Erase one clue, then add one consistent clue in a blank cell: clue count preserved."""
    b = b.copy()
    b[rng.choice(np.flatnonzero(b))] = 0
    while True:
        c, d = rng.integers(16), rng.integers(1, 5)
        if b[c] == 0:
            t = b.copy()
            t[c] = d
            if consistent(t):
                return t


pairs = []
for s, ks in SPLITS.items():
    pool = np.unique(sample(rng, 6*N_ANCHORS, ks) @ P5)
    pool = rng.permutation(pool[~np.isin(pool, s1_codes)])
    used = 0
    for code in pool:
        a = decode(np.array([code]))[0]
        partners = set()
        for _ in range(60):  # bounded attempts per anchor
            if len(partners) == PARTNERS:
                break
            b = a
            for _ in range(rng.choice(SWAPS)):
                b = swap(b)
            join = np.where(a > 0, a, b)
            if (b != a).any() and not ((a > 0) & (b > 0) & (a != b)).any() and consistent(join) and int(b @ P5) not in s1_codes:
                partners.add(int(b @ P5))
        if len(partners) == PARTNERS:
            pairs += [(s, f'{s}{used}', a, decode(np.array([p]))[0]) for p in sorted(partners)]
            used += 1
        if used == N_ANCHORS:
            break
    assert used == N_ANCHORS, (s, used)
A = np.array([p[2] for p in pairs])
B = np.array([p[3] for p in pairs])
split = np.array([p[0] for p in pairs])
anchor_id = np.array([p[1] for p in pairs])
kA, kB = (A > 0).sum(1), (B > 0).sum(1)
assert (kA == kB).all()
SA, SB = completions(A), completions(B)
inter = popcount(SA & SB)
assert (inter > 0).all()
d_c = 1-inter/popcount(SA | SB)
h = (A != B).sum(1)+((A != B) & (A > 0) & (B > 0)).sum(1)
assert (h % 2 == 0).all()
label_diff = np.abs(solvedness(A)-solvedness(B))
stratum = kA*100+h
log(f'{len(A)} pairs; strata {dict(zip(*np.unique(stratum, return_counts=True)))}')


def subgraph(b, c):  # as s1.py
    U = sorted({(i, int(b[i])) for i in range(16) if b[i]} | {(i, int(c[i])) for i in range(16) if c[i]})
    n = 1 << len(U)
    S, code = np.empty((n, 36), np.uint8), np.zeros(n, np.int64)
    S[0] = 255
    for i, (cell, d) in enumerate(U):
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


needed, edge_keys = np.zeros(0, np.int64), np.zeros(0, np.int64)
for a, b in zip(A, B):
    g = subgraph(a, b)
    assert len(g[0]) == g[6], 'pair subgraph is not the full Boolean lattice'  # §39 invariance premise
    needed, edge_keys = np.union1d(needed, g[0]), np.union1d(edge_keys, g[5])
needed_boards = decode(needed)
edge_small = edge_keys//80
edge_cell, edge_digit = (edge_keys % 80)//5, edge_keys % 5
edge_u = np.searchsorted(needed, edge_small)
edge_v = np.searchsorted(needed, edge_small+edge_digit*P5[edge_cell])
m_edges, n_nodes = len(edge_keys), len(needed)
incidence = csr_matrix((np.r_[-np.ones(m_edges), np.ones(m_edges)],
                        (np.r_[np.arange(m_edges), np.arange(m_edges)], np.r_[edge_u, edge_v])), shape=(m_edges, n_nodes))
laplacian = (incidence.T @ incidence).tocsr()
log(f'{n_nodes} subgraph boards; {m_edges} edges')
GAUSS = ((.5-.5*np.sqrt(.6), 5/18), (.5, 8/18), (.5+.5*np.sqrt(.6), 5/18))


def hodge(model):
    work = []
    for chunk in np.array_split(np.arange(m_edges), max(1, m_edges//65536)):
        base = onehot(decode(edge_small[chunk]))
        blank = torch.from_numpy(edge_cell[chunk]*5)
        digit = blank+torch.from_numpy(edge_digit[chunk])
        r = torch.arange(len(chunk))
        w = torch.zeros(len(chunk))
        for t, weight in GAUSS:
            x = base.clone()
            x[r, blank], x[r, digit] = 1-t, t
            f = model(x[:, :, None, None]).detach().flatten(1)
            w -= weight*(f[r, digit]-f[r, blank])
        work.append(w.numpy())
    work = np.concatenate(work).astype(np.float64)
    phi, info = cg(laplacian, incidence.T @ work, rtol=1e-10, maxiter=20000)
    assert info == 0, info
    return phi-phi.mean(), float(np.linalg.norm(work-incidence @ phi)/np.linalg.norm(work))


# ---- Models -------------------------------------------------------------------------
def make(kind, width, seed, random_readout=False):
    torch.manual_seed(seed)
    if kind == 'mlp':
        return torch.nn.Sequential(torch.nn.Linear(80, width), torch.nn.SiLU(), torch.nn.Linear(width, width),
                                   torch.nn.SiLU(), torch.nn.Linear(width, 1))
    m = ProteinScalarEqM(80, width, kind)
    if kind == 'l2' or random_readout:
        torch.nn.init.xavier_uniform_((m.energy_head if kind == 'direct' else m.final_layer).linear.weight)
    return m


def energy(model, Bd):
    with torch.no_grad():
        f = (lambda x: model(x).squeeze(1)) if isinstance(model, torch.nn.Sequential) else model.energy
        return np.concatenate([f(onehot(b)).numpy().ravel() for b in np.array_split(Bd, max(1, len(Bd)//65536))])


ENERGY, INFO = {}, {}
k_needed = (needed_boards > 0).sum(1).astype(np.float64)
ENERGY['oracle'] = -solvedness(needed_boards)
ENERGY['count/-k'], ENERGY['count/+k'] = -k_needed, k_needed
for kind in INIT_KINDS:
    for seed in INIT_SEEDS:
        ENERGY[f'init/{kind}/w{WIDTH}/s{seed}'] = energy(make(kind, WIDTH, seed, random_readout=True), needed_boards)
for seed in NONE_SEEDS:
    name = f'init/none/w{NONE_WIDTH}/s{seed}'
    ENERGY[name], curl = hodge(make('none', NONE_WIDTH, seed, random_readout=True))
    INFO[name] = dict(nonconservative=curl)
log('controls evaluated')

pair_codes = np.union1d(A @ P5, B @ P5)
trng = np.random.default_rng(20261119_3)
pool = np.unique(sample(trng, int(max(SIZES)*1.5), range(4, 11)) @ P5)
pool = pool[~np.isin(pool, pair_codes)]
pool = decode(pool[trng.permutation(len(pool))[:max(SIZES)]])
assert len(pool) == max(SIZES)
pair_boards = {s: decode(np.union1d(A[split == s] @ P5, B[split == s] @ P5)) for s in SPLITS}
pair_u = {s: solvedness(b) for s, b in pair_boards.items()}
ATTAINABLE = np.log(288/np.arange(1, 289))


def objective(uhat, u):
    rounded = ATTAINABLE[np.abs(uhat[:, None]-ATTAINABLE[None]).argmin(1)]
    return dict(r2=float(1-np.sum((uhat-u)**2)/np.sum((u-u.mean())**2)),
                spearman_untied=float(spearmanr(uhat, u)[0]), spearman_rounded=float(spearmanr(rounded, u)[0]))


def train(size, kind, seed, shuffled=False):
    Bt = pool[:size]
    u = solvedness(Bt)
    sd = u.std()
    X, Y = onehot(Bt), torch.tensor((u-np.log(288))/sd, dtype=torch.float32)
    if shuffled:
        Y = Y[torch.from_numpy(np.random.default_rng(20261121).permutation(len(Y)))]
    m = make(kind, WIDTH, seed)
    opt, draws = torch.optim.Adam(m.parameters(), LR), np.random.default_rng(seed)
    for step in range(1, STEPS+1):
        i = torch.from_numpy(draws.integers(len(X), size=BATCH))
        if kind == 'mlp':
            loss = (m(X[i]).squeeze(1)+Y[i]).square().mean()
        else:
            g = torch.from_numpy(draws.uniform(0, 1, (BATCH, 1)).astype(np.float32))
            e = torch.from_numpy(draws.standard_normal((BATCH, 80)).astype(np.float32))
            loss = protein_loss(m, X[i], Y[i], g, e, 'supervised')
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            name = f"{'shuffled' if shuffled else 'trained'}/{kind}/n{size}/s{seed}/step{step}"
            ENERGY[name] = energy(m, needed_boards)
            to_u = lambda E: np.log(288)-E*sd
            INFO[name] = dict(kind=kind, size=size, seed=seed, step=step, shuffled=shuffled,
                              train=objective(to_u(energy(m, Bt[:8000])), u[:8000]),
                              subgraph_boards=objective(to_u(ENERGY[name]), -ENERGY['oracle']),
                              **{s: objective(to_u(energy(m, pair_boards[s])), pair_u[s]) for s in pair_boards})
            log(name, json.dumps({s: round(INFO[name][s]['r2'], 3) for s in ('train', 'id', 'shift')}))


for seed in SEEDS:
    for size in SIZES:
        for kind in KINDS:
            train(size, kind, seed)
for kind in KINDS:
    train(max(SIZES), kind, 0, shuffled=True)
log('training done')

# ---- Geodesics (stored) ---------------------------------------------------------------
NAMES = list(ENERGY)
Z = np.stack([(e-e.mean())/e.std() for e in (ENERGY[n] for n in NAMES)])


def pair_distances(k):
    codes, src, dst, s, t, _, _ = subgraph(A[k], B[k])
    idx = np.searchsorted(needed, codes)
    out = np.empty(len(NAMES))
    for j in range(len(NAMES)):
        e = Z[j, idx]
        w = np.exp(BETA*(e[src]+e[dst])/2)
        out[j] = dijkstra(csr_matrix((w, (src, dst)), shape=(len(codes),)*2), directed=False, indices=s)[t]
    return out


with mp.get_context('fork').Pool(7) as p:
    D = np.stack(p.map(pair_distances, range(len(A)), chunksize=8), 1)
log('geodesics done')
for name in ('count/-k', 'count/+k'):  # §39: clue-count energies are constant within (k, h) strata
    d = D[NAMES.index(name)]
    assert all(np.ptp(d[stratum == v]) <= 1e-9*np.abs(d[stratum == v]).max() for v in np.unique(stratum)), name
if not SMOKE:
    np.savez_compressed(DIST, names=np.array(NAMES), D=D, A=A, B=B, split=split, anchor_id=anchor_id,
                        d_c=d_c, h=h, k=kA, label_diff=label_diff)


# ---- Statistics -------------------------------------------------------------------------
def partial_rho(x, y, z):
    Zm = np.c_[np.ones(len(z)), rankdata(z)]
    res = lambda v: (r := rankdata(v))-Zm @ np.linalg.lstsq(Zm, r, rcond=None)[0]
    rx, ry = res(x), res(y)
    return float(rx @ ry/np.sqrt((rx @ rx)*(ry @ ry))) if rx.any() and ry.any() else np.nan


def stratified_rho(d, idx):
    """Pair-weighted mean over (k, h) strata; a stratum where d is constant contributes 0 (not skipped),
    so clue-count energies score exactly 0 rather than undefined."""
    num = den = 0.
    for v in np.unique(stratum[idx]):
        m = idx[stratum[idx] == v]
        if len(m) >= MIN_STRATUM and np.ptp(d_c[m]) > 0:
            r = partial_rho(d[m], d_c[m], label_diff[m]) if np.ptp(d[m]) > 1e-9*np.abs(d[m]).max() else 0.
            if np.isfinite(r):
                num += len(m)*r
                den += len(m)
    return num/den if den else np.nan


boot = np.random.default_rng(20261119_4)
REPS = {}
for s in SPLITS:
    groups = [np.flatnonzero(anchor_id == a) for a in np.unique(anchor_id[split == s])]
    REPS[s] = [np.concatenate(groups)]+[np.concatenate([groups[g] for g in boot.integers(len(groups), size=len(groups))])
                                       for _ in range(N_BOOT)]
def score(job):
    j, s = job
    return [stratified_rho(D[j], r) for r in REPS[s]]


jobs = [(j, s) for s in SPLITS for j in range(len(NAMES))]
with mp.get_context('fork').Pool(7) as p:
    out = p.map(score, jobs, chunksize=4)
L = {s: np.array([o for (j, ss), o in zip(jobs, out) if ss == s]) for s in SPLITS}
log('bootstrap done')
for s in SPLITS:
    assert L[s][NAMES.index('count/-k'), 0] == 0, 'clue-count energy must score exactly 0'

result = dict(protocol='spec §39', smoke=SMOKE, beta=BETA, n_pairs=len(A), n_boot=N_BOOT,
              strata={s: {int(v): int(c) for v, c in zip(*np.unique(stratum[split == s], return_counts=True))} for s in SPLITS},
              energies={})
init = [j for j, n in enumerate(NAMES) if n.startswith('init/')]
FB = {s: float(np.median(L[s][init, 0])) for s in L}
result.update(free_baseline=FB, null_band={s: np.percentile(L[s][init, 0], [2.5, 97.5]).tolist() for s in L})
oracle = NAMES.index('oracle')
result['V'] = {s: dict(L=float(L[s][oracle, 0]), ci95=np.nanpercentile(L[s][oracle, 1:], [2.5, 97.5]).tolist(),
                       passed=bool(np.nanpercentile(L[s][oracle, 1:], 2.5) > 0)) for s in L}
for j, n in enumerate(NAMES):
    result['energies'][n] = dict(INFO.get(n, {}), **{f'L_{s}': float(L[s][j, 0]) for s in L},
                                 **{f'L_{s}_ci95': np.nanpercentile(L[s][j, 1:], [2.5, 97.5]).tolist() for s in L})
trained = [j for j, n in enumerate(NAMES) if n.startswith('trained/')]
final = [j for j in trained if INFO[NAMES[j]]['step'] == STEPS]
result['D1'] = {s: dict(spearman_final=float(spearmanr([INFO[NAMES[j]][s]['r2'] for j in final], L[s][final, 0]-FB[s])[0]),
                        spearman_all_checkpoints=float(spearmanr([INFO[NAMES[j]][s]['r2'] for j in trained], L[s][trained, 0]-FB[s])[0]),
                        n_final=len(final)) for s in L}
seed_range = {s: float(max(np.ptp([L[s][NAMES.index(f'trained/{k}/n{n}/s{sd}/step{STEPS}'), 0] for sd in SEEDS])
                           for k in KINDS for n in SIZES)) for s in L}
tests = []
for s in L:
    for a, b in itertools.combinations(trained, 2):
        ia, ib = INFO[NAMES[a]], INFO[NAMES[b]]
        if abs(ia[s]['r2']-ib[s]['r2']) <= 0.02 and abs(ia['subgraph_boards']['r2']-ib['subgraph_boards']['r2']) <= 0.02:
            diff = L[s][a]-L[s][b]
            sd = np.nanstd(diff[1:])
            z = float(diff[0]/sd) if sd > 0 else 0.
            tests.append(dict(split=s, a=NAMES[a], b=NAMES[b], dX=ia[s]['r2']-ib[s]['r2'],
                              dX_subgraph=ia['subgraph_boards']['r2']-ib['subgraph_boards']['r2'],
                              dL=float(diff[0]), z=z, p=float(2*norm.sf(abs(z)))))
alive = True
for rank, i in enumerate(np.argsort([t['p'] for t in tests])):  # Holm step-down
    alive = alive and tests[i]['p'] <= 0.05/(len(tests)-rank)
    tests[i]['holm_reject'] = bool(alive)
    tests[i]['exceeds_seed_range'] = bool(abs(tests[i]['dL']) > seed_range[tests[i]['split']])
result['D2'] = dict(n_tests=len(tests), seed_range=seed_range,
                    supported={s: any(t['holm_reject'] and t['exceeds_seed_range'] for t in tests if t['split'] == s) for s in L},
                    n_holm={s: sum(t['holm_reject'] for t in tests if t['split'] == s) for s in L},
                    n_holm_and_range={s: sum(t['holm_reject'] and t['exceeds_seed_range'] for t in tests if t['split'] == s) for s in L},
                    top=sorted(tests, key=lambda t: t['p'])[:40])
log('V', json.dumps(result['V']), 'FB', json.dumps(FB), 'D1', json.dumps(result['D1']),
    'D2', json.dumps({k: v for k, v in result['D2'].items() if k != 'top'}))
if SMOKE:
    if os.environ.get('S2_SMOKE_OUT'):
        Path(os.environ['S2_SMOKE_OUT']).write_text(json.dumps(result, indent=1))
    log('SMOKE OK; nothing written to experiments/')
else:
    DEST.write_text(json.dumps(result, indent=1))
    log('wrote', DEST, DIST)
