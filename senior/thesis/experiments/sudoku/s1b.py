"""S1b (spec §38): free landscape baseline + objective-landscape dose-response on S1's pairs.

Reads s1-results.npz (pairs and stored S1 distances); never modifies S1. Writes s1b-results.json
and caches energies in CACHE (a scratch directory). `--smoke` runs a tiny version, writes nothing.
The instrument (subgraph, geodesic, partial_rho, stratified_rho, hodge) is copied verbatim from s1.py.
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
CACHE = Path(os.environ.get('S1B_CACHE', HERE))
DEST = HERE/'s1b-results.json'
if not SMOKE:
    assert not DEST.exists(), 'Refusing to overwrite S1b evidence.'
BETA, MIN_STRATUM, N_BOOT = 1.0, (5 if SMOKE else 20), (50 if SMOKE else 1000)
SIZES, KINDS, WIDTHS = ((300,) if SMOKE else (4000, 16000, 64000)), ('mlp', 'direct', 'dot'), ((32,) if SMOKE else (128, 512))
STEPS, CHECKPOINTS, LR, BATCH = (60, (20, 60), 1e-3, 64) if SMOKE else (10000, (1000, 3000, 10000), 1e-3, 256)
INIT_KINDS, INIT_SEEDS, NONE_SEEDS = ('direct', 'dot', 'l2', 'mlp'), range(1 if SMOKE else 5), range(1 if SMOKE else 3)
P5 = 5**np.arange(16, dtype=np.int64)
t0 = time.time()
log = lambda *a: print(*a, f'[{time.time()-t0:.0f}s]', flush=True)

# ---- Exact combinatorics (as s1.py) --------------------------------------------------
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


def solvedness(B):
    n = popcount(completions(B))
    assert (n > 0).all()
    return np.log(288/n)


def sample(rng, n, ks):
    g = G[rng.integers(288, size=n)]
    k = rng.choice(np.array(ks), n)
    return np.where(rng.random((n, 16)).argsort(1) < k[:, None], g, 0).astype(np.int8)


onehot = lambda B: torch.tensor(np.eye(5, dtype=np.float32)[B].reshape(len(B), 80))

# ---- S1 pairs and stored distances ----------------------------------------------------
with np.load(HERE/'s1-results.npz', allow_pickle=False) as saved:
    S1 = {k: saved[k] for k in saved.files if k.startswith(('pairs/', 'dist/')) and ('beta1' in k or k.startswith('pairs/'))}
    S1_META = json.loads(str(saved['metadata/json']))
A, B, split, anchor_id = S1['pairs/anchor'], S1['pairs/partner'], S1['pairs/split'], S1['pairs/anchor_id']
d_c, h, label_diff = 1-S1['pairs/jaccard'], S1['pairs/h'], S1['pairs/label_diff']
if SMOKE:
    keep = np.flatnonzero(np.isin(anchor_id, np.unique(anchor_id)[::8]))
    A, B, split, anchor_id, d_c, h, label_diff = (v[keep] for v in (A, B, split, anchor_id, d_c, h, label_diff))
    S1 = {k: (v[keep] if k.startswith('dist/') else v) for k, v in S1.items()}


def subgraph(b, c):  # verbatim from s1.py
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
            np.concatenate(keys))


needed, edge_keys = np.zeros(0, np.int64), np.zeros(0, np.int64)
for a, b in zip(A, B):
    g = subgraph(a, b)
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
log(f'{len(A)} pairs; {n_nodes} subgraph boards; {m_edges} edges')

GAUSS = ((.5-.5*np.sqrt(.6), 5/18), (.5, 8/18), (.5+.5*np.sqrt(.6), 5/18))


def hodge(model):  # s1.py's hodge, unconditional field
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
    if kind == 'mlp':  # plain regressor reference (as the dev diagnostic)
        return torch.nn.Sequential(torch.nn.Linear(80, width), torch.nn.SiLU(), torch.nn.Linear(width, width),
                                   torch.nn.SiLU(), torch.nn.Linear(width, 1))
    m = ProteinScalarEqM(80, width, kind)
    if kind == 'l2' or random_readout:  # zero readout => constant energy / zero field (see §38)
        torch.nn.init.xavier_uniform_((m.energy_head if kind == 'direct' else m.final_layer).linear.weight)
    return m


def energy(model, Bd):
    with torch.no_grad():
        f = (lambda x: model(x).squeeze(1)) if isinstance(model, torch.nn.Sequential) else model.energy
        return np.concatenate([f(onehot(b)).numpy().ravel() for b in np.array_split(Bd, max(1, len(Bd)//65536))])


ENERGY, INFO = {}, {}  # name -> raw energy on needed boards; name -> metadata
k_needed = (needed_boards > 0).sum(1).astype(np.float64)
ENERGY['oracle'] = -solvedness(needed_boards)
ENERGY['count/-k'], ENERGY['count/+k'] = -k_needed, k_needed
for kind in INIT_KINDS:
    for width in WIDTHS:
        for seed in INIT_SEEDS:
            ENERGY[f'init/{kind}/w{width}/s{seed}'] = energy(make(kind, width, seed, random_readout=True), needed_boards)
for seed in NONE_SEEDS:
    phi, curl = hodge(make('none', WIDTHS[0], seed, random_readout=True))
    ENERGY[f'init/none/w{WIDTHS[0]}/s{seed}'], INFO[f'init/none/w{WIDTHS[0]}/s{seed}'] = phi, dict(nonconservative=curl)
log('controls evaluated')

# Training pool: S1 sampler over k in [4, 10]; every pair board excluded exactly.
pair_codes = np.union1d(A @ P5, B @ P5)
rng = np.random.default_rng(20261118)
pool = np.unique(sample(rng, int(max(SIZES)*1.5), range(4, 11)) @ P5)
pool = pool[~np.isin(pool, pair_codes)]
pool = decode(pool[rng.permutation(len(pool))[:max(SIZES)]])
assert len(pool) == max(SIZES)
pair_boards = {s: decode(np.union1d(A[split == s] @ P5, B[split == s] @ P5)) for s in ('id', 'shift')}
pair_u = {s: solvedness(b) for s, b in pair_boards.items()}
ATTAINABLE = np.log(288/np.arange(1, 289))


def objective(uhat, u):
    rounded = ATTAINABLE[np.abs(uhat[:, None]-ATTAINABLE[None]).argmin(1)]
    return dict(r2=float(1-np.sum((uhat-u)**2)/np.sum((u-u.mean())**2)),
                spearman_untied=float(spearmanr(uhat, u)[0]), spearman_rounded=float(spearmanr(rounded, u)[0]))


def train(size, kind, width, seed, shuffled=False):
    Bt = pool[:size]
    u = solvedness(Bt)
    sd = u.std()
    X, Y = onehot(Bt), torch.tensor((u-np.log(288))/sd, dtype=torch.float32)
    if shuffled:
        Y = Y[torch.from_numpy(np.random.default_rng(20261121).permutation(len(Y)))]
    m = make(kind, width, seed)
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
            tag = 'shuffled' if shuffled else 'trained'
            name = f'{tag}/{kind}/w{width}/n{size}/s{seed}/step{step}'
            ENERGY[name] = energy(m, needed_boards)
            to_u = lambda E: np.log(288)-E*sd
            INFO[name] = dict(kind=kind, width=width, size=size, seed=seed, step=step, shuffled=shuffled,
                              train=objective(to_u(energy(m, Bt[:8000])), u[:8000]),
                              subgraph_boards=objective(to_u(ENERGY[name]), -ENERGY['oracle']),
                              **{s: objective(to_u(energy(m, pair_boards[s])), pair_u[s]) for s in pair_boards})
            log(name, json.dumps({s: round(INFO[name][s]['r2'], 3) for s in ('train', 'id', 'shift')}))


for size in SIZES:
    for kind in KINDS:
        for width in WIDTHS:
            train(size, kind, width, 0)
for kind in KINDS:
    for width in WIDTHS:
        train(max(SIZES), kind, width, 1)
for kind in KINDS:
    train(max(SIZES), kind, max(WIDTHS), 0, shuffled=True)
log('training done')

# ---- Geodesics: all energies per pair subgraph, in parallel --------------------------
NAMES = list(ENERGY)
Z = np.stack([(e-e.mean())/e.std() for e in (ENERGY[n] for n in NAMES)]).astype(np.float64)  # standardized, as s1.py


def pair_distances(k):
    codes, src, dst, s, t, _ = subgraph(A[k], B[k])
    idx = np.searchsorted(needed, codes)
    out = np.empty(len(NAMES))
    for j in range(len(NAMES)):
        e = Z[j, idx]
        w = np.exp(BETA*(e[src]+e[dst])/2)
        out[j] = dijkstra(csr_matrix((w, (src, dst)), shape=(len(codes),)*2), directed=False, indices=s)[t]
    return out


with mp.get_context('fork').Pool(7) as p:
    D = np.stack(p.map(pair_distances, range(len(A)), chunksize=8), 1)  # (energies, pairs)
log('geodesics done')
for j, n in enumerate(NAMES):  # oracle must reproduce S1's stored distances (full pair set only:
    if n == 'oracle' and not SMOKE:  # standardization is over the needed boards of all pairs)
        assert np.allclose(D[j], S1['dist/oracle/beta1'], rtol=1e-9, atol=0), 'oracle distances differ from S1'
for key in sorted(k for k in S1 if k.startswith('dist/') and '/shuffled/' in k):
    NAMES.append('s1shuffled/'+key.split('/')[1]+'/'+key.split('/')[3])
    D = np.vstack([D, S1[key][None]])


# ---- Statistics (verbatim instrument) -------------------------------------------------
def partial_rho(x, y, z):
    Zm = np.c_[np.ones(len(z)), rankdata(z)]
    res = lambda v: (r := rankdata(v))-Zm @ np.linalg.lstsq(Zm, r, rcond=None)[0]
    rx, ry = res(x), res(y)
    return float(rx @ ry/np.sqrt((rx @ rx)*(ry @ ry))) if rx.any() and ry.any() else np.nan


def stratified_rho(d, idx):
    num = den = 0.
    for v in np.unique(h[idx]):
        m = idx[h[idx] == v]
        if len(m) >= MIN_STRATUM and np.ptp(d[m]) > 0 and np.ptp(d_c[m]) > 0:
            r = partial_rho(d[m], d_c[m], label_diff[m])
            if np.isfinite(r):
                num += len(m)*r
                den += len(m)
    return num/den if den else np.nan


boot = np.random.default_rng(20261119)  # same generator and order as s1.py: identical replicates
REPS = {}
for s in ('id', 'shift'):
    groups = [np.flatnonzero(anchor_id == a) for a in np.unique(anchor_id[split == s])]
    REPS[s] = [np.concatenate(groups)]+[np.concatenate([groups[g] for g in boot.integers(len(groups), size=len(groups))])
                                       for _ in range(N_BOOT)]


def score(job):
    j, s = job
    return [stratified_rho(D[j], r) for r in REPS[s]]


jobs = [(j, s) for s in ('id', 'shift') for j in range(len(NAMES))]
with mp.get_context('fork').Pool(7) as p:
    out = p.map(score, jobs, chunksize=4)
L = {s: np.array([o for (j, ss), o in zip(jobs, out) if ss == s]) for s in ('id', 'shift')}  # (energies, 1+N_BOOT)
log('bootstrap done')
if not SMOKE:  # reproduce §37 point estimates from the shared instrument
    ref = {(r['split'], r['energy']): r['partial_rho'] for r in S1_META['landscape'] if r['beta'] == 1.0}
    for s in ('id', 'shift'):
        assert abs(L[s][NAMES.index('oracle'), 0]-ref[s, 'oracle']) < 1e-9
        j = NAMES.index('s1shuffled/direct/seed0')
        assert abs(L[s][j, 0]-ref[s, 'direct/shuffled/seed0']) < 1e-9

result = dict(protocol='spec §38', smoke=SMOKE, beta=BETA, n_pairs=len(A), n_boot=N_BOOT, energies={})
init = [j for j, n in enumerate(NAMES) if n.startswith('init/')]
FB = {s: float(np.median(L[s][init, 0])) for s in L}
band = {s: np.percentile(L[s][init, 0], [2.5, 97.5]).tolist() for s in L}
result.update(free_baseline=FB, null_band=band)
for j, n in enumerate(NAMES):
    result['energies'][n] = dict(INFO.get(n, {}), **{f'L_{s}': float(L[s][j, 0]) for s in L},
                                 **{f'L_{s}_ci95': np.nanpercentile(L[s][j, 1:], [2.5, 97.5]).tolist() for s in L},
                                 **{f'anchor_rho_{s}': float(spearmanr(-ENERGY[n][np.searchsorted(needed, np.unique(A[split == s] @ P5))],
                                                                       solvedness(decode(np.unique(A[split == s] @ P5))))[0])
                                    for s in L if n in ENERGY})

# D-1: dose across final checkpoints of non-shuffled fits. D-2: equal objective, different landscape.
trained = [j for j, n in enumerate(NAMES) if n.startswith('trained/')]
final = [j for j in trained if INFO[NAMES[j]]['step'] == STEPS]
result['D1'] = {s: dict(spearman_final=float(spearmanr([INFO[NAMES[j]][s]['r2'] for j in final], L[s][final, 0]-FB[s])[0]),
                        spearman_all_checkpoints=float(spearmanr([INFO[NAMES[j]][s]['r2'] for j in trained], L[s][trained, 0]-FB[s])[0]),
                        n_final=len(final)) for s in L}
seed_gap = float(max(abs(L[s][NAMES.index(f'trained/{k}/w{w}/n{max(SIZES)}/s0/step{STEPS}'), 0]
                   - L[s][NAMES.index(f'trained/{k}/w{w}/n{max(SIZES)}/s1/step{STEPS}'), 0])
               for s in L for k in KINDS for w in WIDTHS))
tests = []
for s in L:
    for a, b in itertools.combinations(trained, 2):
        if abs(INFO[NAMES[a]][s]['r2']-INFO[NAMES[b]][s]['r2']) <= 0.02:
            diff = L[s][a]-L[s][b]
            sd = np.nanstd(diff[1:])
            z = diff[0]/sd if sd > 0 else 0.
            tests.append(dict(split=s, a=NAMES[a], b=NAMES[b], dX=INFO[NAMES[a]][s]['r2']-INFO[NAMES[b]][s]['r2'],
                              dY=float(diff[0]), z=float(z), p=float(2*norm.sf(abs(z)))))
order = np.argsort([t['p'] for t in tests])
alive = True
for rank, i in enumerate(order):  # Holm step-down
    alive = alive and tests[i]['p'] <= 0.05/(len(tests)-rank)
    tests[i]['holm_reject'] = bool(alive)
    tests[i]['exceeds_seed_gap'] = bool(abs(tests[i]['dY']) > seed_gap)
result['D2'] = dict(n_tests=len(tests), seed_gap=seed_gap,
                    supported=any(t['holm_reject'] and t['exceeds_seed_gap'] for t in tests),
                    n_holm=sum(t['holm_reject'] for t in tests),
                    n_holm_and_gap=sum(t['holm_reject'] and t['exceeds_seed_gap'] for t in tests),
                    top=sorted(tests, key=lambda t: t['p'])[:25])
log('FB', json.dumps(FB), 'band', json.dumps(band), 'D1', json.dumps(result['D1']),
    'D2', json.dumps({k: v for k, v in result['D2'].items() if k != 'top'}))
if SMOKE:
    if os.environ.get('S1B_SMOKE_OUT'):  # optional, for testing the figure script
        Path(os.environ['S1B_SMOKE_OUT']).write_text(json.dumps(result, indent=1))
    log('SMOKE OK; S1 evidence untouched')
else:
    DEST.write_text(json.dumps(result, indent=1))
    log('wrote', DEST)
