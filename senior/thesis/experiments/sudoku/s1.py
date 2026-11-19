"""S1: does a Scalar EqM energy trained on a per-board objective induce a landscape
whose geometry recovers completion-set similarity on 4x4 Sudoku? Spec: README.md.

Order: `--tune` (blinded hyperparameter selection on a validation split of the training
boards; never constructs evaluation pairs; writes s1-tuning.json), then the full run
(reads s1-tuning.json, writes s1-results.npz). `--smoke` exercises either path quickly and
writes nothing. Completed evidence is never overwritten.
"""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata, spearmanr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM, eqm_loss, protein_loss, CANONICAL_COMMIT

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
SMOKE, TUNE = '--smoke' in sys.argv, '--tune' in sys.argv
DEST, TUNING = HERE/'s1-results.npz', HERE/'s1-tuning.json'
if not SMOKE:
    assert not (TUNING if TUNE else DEST).exists(), 'Refusing to overwrite S1 evidence.'
    assert TUNE or TUNING.exists(), 'Run --tune first.'
BATCH = 256
# Predeclared grid (steps, lr, width); seed 0; select by validation objective only.
GRID = [(steps, lr, width) for steps in (5000, 20000) for lr in (1e-3, 3e-4) for width in (128, 256)]
if SMOKE:
    GRID = [(200, 1e-3, 128), (200, 3e-4, 128)]
SMOKE_CONFIG = (300, 1e-3, 128)
GATE = 0.9  # validation Spearman; for the class-conditional arm, 0.9 x the binning ceiling
N_CLASSES = 8  # quantile bins of u for label-aware base EqM (fewer if quantiles tie)
SEEDS = range(1 if SMOKE else 3)
BETAS, PRIMARY_BETA = (0.5, 1.0, 2.0, 4.0), 1.0
TRAIN_K, SHIFT_K = range(6, 11), range(3, 6)  # clue counts
N_TRAIN, N_ANCHORS, PARTNERS, MAX_EDITS = 20000, (30 if SMOKE else 200), 10, 6
MIN_STRATUM, N_BOOT = 20, (50 if SMOKE else 1000)
ARMS = ('supervised', 'combined', 'eqm_only', 'shuffled')
# Canonical EqM parameterizations (original EqM: none/l2/dot; ours: direct). 'none' has no
# energy, so no supervised term exists for it; its landscape is the Hodge potential below.
# 'conditional' = label-aware base EqM: solvedness bin through the canonical y input.
VARIANTS = {'direct': ARMS, 'l2': ARMS, 'dot': ARMS, 'none': ('eqm_only', 'conditional')}  # + exact 'oracle'
TUNED_ARM = {'direct': 'supervised', 'l2': 'supervised', 'dot': 'supervised', 'none': 'conditional'}
P5 = 5**np.arange(16, dtype=np.int64)
t0 = time.time()

# ---- Exact combinatorics: grids, completion sets S(b) as 288-bit sets --------------
rows = list(itertools.permutations(range(1, 5)))
G = np.array([np.ravel(g) for g in itertools.product(rows, repeat=4)
              if all(len(set(col)) == 4 for col in zip(*g))
              and all(len({g[r+i][c+j] for i in (0, 1) for j in (0, 1)}) == 4 for r in (0, 2) for c in (0, 2))])
assert len(G) == 288
# M[cell, digit] = packed indicator of grids agreeing with that assignment; digit 0 = blank = all grids.
M = np.stack([np.stack([np.packbits(np.ones(288, bool) if d == 0 else G[:, c] == d) for d in range(5)])
              for c in range(16)])  # (16, 5, 36) uint8


def popcount(packed):
    return np.unpackbits(packed, axis=-1).sum(-1)


def completions(boards):
    """S(b) for boards (N,16) in {0..4}; chunked to bound memory."""
    out = [np.bitwise_and.reduce(M[np.arange(16), b], axis=1) for b in np.array_split(boards, max(1, len(boards)//65536))]
    return np.concatenate(out)


def decode(codes):
    return ((codes[:, None]//P5) % 5).astype(np.int8)


def solvedness(boards):
    """u(b) = log(288/|S(b)|): 0 for the empty board, log 288 for a unique completion."""
    n = popcount(completions(boards))
    assert (n > 0).all(), 'inconsistent board'
    return np.log(288/n)


assert popcount(completions(np.zeros((1, 16), np.int8)))[0] == 288 and solvedness(G[:3].astype(np.int8)).max() == np.log(288)


# ---- Data: training boards, held-out anchors, edit-walk partners ------------------
def sample(rng, n, ks):
    g = G[rng.integers(288, size=n)]
    k = rng.choice(np.array(ks), n)
    keep = rng.random((n, 16)).argsort(1) < k[:, None]
    return np.where(keep, g, 0).astype(np.int8)


rng = np.random.default_rng(20261117)
train = decode(np.unique(sample(rng, N_TRAIN, TRAIN_K) @ P5))
train_codes = set((train @ P5).tolist())  # anchors exclude train and validation boards
order = np.random.default_rng(20261120).permutation(len(train))
val, train = train[order[:len(train)//5]], train[order[len(train)//5:]]
u_train, u_val = solvedness(train), solvedness(val)
sd_u = u_train.std()
X = torch.tensor(np.eye(5, dtype=np.float32)[train].reshape(len(train), 80))
edges = np.unique(np.quantile(u_train, np.linspace(0, 1, N_CLASSES+1)[1:-1]))
to_bin = lambda u: np.searchsorted(edges, u, side='right')
N_CLASSES = len(edges)+1
Y_bin = torch.from_numpy(to_bin(u_train))
BIN_CEILING = float(spearmanr(to_bin(u_val), u_val)[0])  # best Spearman any bin predictor can reach
# protein_loss fits E = -Y = log|S|/sd >= 0: an increasing affine map of -u, chosen
# because l2 energy (1/2)|G|^2 cannot be negative. Landscape metrics are affine invariant.
Y = torch.tensor((u_train-np.log(288))/sd_u, dtype=torch.float32)
Y_shuffled = Y[torch.from_numpy(np.random.default_rng(20261118).permutation(len(Y)))]


# ---- Training: identical draws across arms within a seed (paired design) ----------
def fit(seed, ebm, arm, config):
    steps, lr, width = config
    torch.manual_seed(seed)
    reference = ProteinScalarEqM(80, width)
    model = ProteinScalarEqM(80, width, ebm, classes=N_CLASSES if arm == 'conditional' else 1)
    # Readout/label-table sizes differ, so clone every shared tensor from one seeded reference.
    own = model.state_dict()
    shared = {k: v for k, v in reference.state_dict().items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(shared, strict=False)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in shared.items())
    if ebm == 'l2':
        # Zero readout => G = 0 => grad_theta (1/2)|G|^2 = G^T dG/dtheta = 0: an exact stationary
        # point of every loss. Keep the canonical xavier init (skip only the zeroing) for l2.
        torch.nn.init.xavier_uniform_(model.final_layer.linear.weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    draws = np.random.default_rng(seed)
    labels = Y_shuffled if arm == 'shuffled' else Y
    objective = 'supervised' if arm == 'shuffled' else arm
    for step in range(steps):
        i = torch.from_numpy(draws.integers(len(X), size=BATCH))
        gamma = torch.from_numpy(draws.uniform(0, 1, (BATCH, 1)).astype(np.float32))
        noise = torch.from_numpy(draws.standard_normal((BATCH, 80)).astype(np.float32))
        if arm == 'conditional':  # same 0.1 scale as protein_loss's eqm_only term
            loss = 0.1*eqm_loss(model, X[i], gamma, noise, Y_bin[i])
        else:
            loss = protein_loss(model, X[i], labels[i], gamma, noise, objective)
        assert torch.isfinite(loss), (seed, ebm, arm, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


def onehot(boards):
    return torch.tensor(np.eye(5, dtype=np.float32)[boards].reshape(len(boards), 80))


def raw_energy(model, boards):
    with torch.no_grad():
        return np.concatenate([model.energy(onehot(b)).numpy().ravel()
                               for b in np.array_split(boards, max(1, len(boards)//131072))])


def field(model, x, y=None):
    labels = None if y is None else torch.full((len(x),), y, dtype=torch.long)
    return model(x[:, :, None, None], None, labels).detach().flatten(1)


def objective_score(model, ebm, arm, boards):
    """Per-board prediction of solvedness, or None when the fit has no per-board objective.
    Conditional base EqM: the class whose field has the board closest to equilibrium
    (EqM's defining property: data are fixed points of their conditional field)."""
    if arm == 'conditional':
        x = onehot(boards)
        return torch.stack([field(model, x, y).norm(dim=1) for y in range(N_CLASSES)], 1).argmin(1).numpy()
    return None if ebm == 'none' else -raw_energy(model, boards)


def gate(arm, rho):
    if arm not in ('supervised', 'combined', 'conditional'):
        return None  # controls have no objective to pass
    return bool(rho >= GATE*(BIN_CEILING if arm == 'conditional' else 1))


if TUNE:
    tuning = {'grid': GRID, 'gate': GATE, 'bin_ceiling': BIN_CEILING, 'n_classes': N_CLASSES}
    print(f'{N_CLASSES} classes; bin ceiling {BIN_CEILING:.3f}', flush=True)
    for ebm, arm in TUNED_ARM.items():
        trials = []
        for config in GRID:
            rho = float(spearmanr(objective_score(fit(0, ebm, arm, config), ebm, arm, val), u_val)[0])
            trials.append(dict(config=config, val_rho=rho))
            print(ebm, arm, config, f'val_rho={rho:.3f}', f'{time.time()-t0:.0f}s', flush=True)
        # Highest validation rho; ties go to fewer steps, smaller width, then larger lr.
        # A constant predictor (rho = NaN) carries no information and ranks last.
        best = max(trials, key=lambda r: (round(np.nan_to_num(r['val_rho'], nan=-np.inf), 3),
                                          -r['config'][0], -r['config'][2], r['config'][1]))
        tuning[ebm] = dict(arm=arm, trials=trials, config=best['config'], val_rho=best['val_rho'],
                           gate_passed=gate(arm, best['val_rho']))
        print(ebm, 'selected', json.dumps(tuning[ebm]['config']), 'gate', tuning[ebm]['gate_passed'], flush=True)
    if not SMOKE:
        TUNING.write_text(json.dumps(tuning, indent=1))
    print(f'TUNE done; {"nothing written" if SMOKE else TUNING}; {time.time()-t0:.0f}s')
    sys.exit()
config_for = (lambda ebm: SMOKE_CONFIG) if SMOKE else (lambda ebm, t=json.loads(TUNING.read_text()): tuple(t[ebm]['config']))


def held_out(ks, n):
    pool = np.unique(np.array([b for b in sample(rng, 4*n, ks) if int(b @ P5) not in train_codes]), axis=0)
    assert len(pool) >= n, ks
    return pool[rng.permutation(len(pool))[:n]]


def walk(b, r):
    """r random consistent single-assignment edits: erase a clue or add a consistent clue."""
    b = b.copy()
    for _ in range(r):
        while True:
            c = rng.integers(16)
            if b[c]:
                b[c] = 0
                break
            t = b.copy()
            t[c] = rng.integers(1, 5)
            if popcount(completions(t[None]))[0]:
                b = t
                break
    return b


pairs = []  # (split, anchor_id, anchor, partner)
for split, ks in (('id', TRAIN_K), ('shift', SHIFT_K)):
    for a, b in enumerate(held_out(ks, N_ANCHORS)):
        for _ in range(PARTNERS):
            c = walk(b, rng.integers(1, MAX_EDITS+1))
            if (c != b).any():
                pairs.append((split, f'{split}{a}', b, c))
A = np.array([p[2] for p in pairs])
B = np.array([p[3] for p in pairs])
split = np.array([p[0] for p in pairs])
anchor_id = np.array([p[1] for p in pairs])
SA, SB = completions(A), completions(B)
jaccard = popcount(SA & SB)/popcount(SA | SB)
d_c = 1-jaccard  # Jaccard distance: the ground-truth closeness
# h = |b Δ b'| over assignment sets (a changed digit counts 2) = unweighted Hasse distance
h = (A != B).sum(1)+((A != B) & (A > 0) & (B > 0)).sum(1)
label_diff = np.abs(solvedness(A)-solvedness(B))
print(f'{len(pairs)} pairs; J>0 fraction {np.mean(jaccard > 0):.2f}; {time.time()-t0:.0f}s', flush=True)


# ---- Pair subgraph: consistent boards built only from assignments of b or b' ------
def subgraph(b, c):
    U = sorted({(i, int(b[i])) for i in range(16) if b[i]} | {(i, int(c[i])) for i in range(16) if c[i]})
    n = 1 << len(U)
    assert len(U) <= 16
    S, code = np.empty((n, 36), np.uint8), np.zeros(n, np.int64)
    S[0] = 255
    for i, (cell, d) in enumerate(U):  # subset DP: S[s | bit i] = S[s] & M[assignment i]
        lo = 1 << i
        S[lo:2*lo] = S[:lo] & M[cell, d]
        code[lo:2*lo] = code[:lo]+d*P5[cell]
    nodes = np.flatnonzero(S.any(1))  # conflicting digits in one cell give S = empty
    inverse = np.full(n, -1)
    inverse[nodes] = np.arange(len(nodes))
    src, dst, keys = [], [], []
    for i, (cell, d) in enumerate(U):
        nbr = nodes ^ (1 << i)
        keep = (nbr > nodes) & (inverse[nbr] >= 0)  # edge: board -> board + assignment i
        src.append(inverse[nodes[keep]])
        dst.append(inverse[nbr[keep]])
        keys.append(code[nodes[keep]]*80+cell*5+d)  # global edge id: (smaller board, added clue)
    mask = lambda x: sum(1 << i for i, (cell, d) in enumerate(U) if x[cell] == d)
    return (code[nodes], np.concatenate(src), np.concatenate(dst), inverse[mask(b)], inverse[mask(c)],
            np.concatenate(keys))


def geodesic(graph, energy, beta):
    codes, src, dst, s, t, _ = graph
    e = energy(codes)
    w = np.exp(beta*(e[src]+e[dst])/2) if beta else np.ones(len(src))
    n = len(codes)
    return dijkstra(csr_matrix((w, (src, dst)), shape=(n, n)), directed=False, indices=s)[t]


# Pass 1: every board any geodesic can visit, so each energy is evaluated once per board.
needed, edge_keys = np.zeros(0, np.int64), np.zeros(0, np.int64)
for a, b in zip(A, B):
    graph = subgraph(a, b)
    needed, edge_keys = np.union1d(needed, graph[0]), np.union1d(edge_keys, graph[5])
# Union graph (connected: every pair subgraph contains the empty board) for the Hodge solve.
edge_small = edge_keys//80
edge_cell, edge_digit = (edge_keys % 80)//5, edge_keys % 5
edge_u = np.searchsorted(needed, edge_small)
edge_v = np.searchsorted(needed, edge_small+edge_digit*P5[edge_cell])
assert (needed[edge_v] == edge_small+edge_digit*P5[edge_cell]).all()
m_edges, n_nodes = len(edge_keys), len(needed)
incidence = csr_matrix((np.r_[-np.ones(m_edges), np.ones(m_edges)],
                        (np.r_[np.arange(m_edges), np.arange(m_edges)], np.r_[edge_u, edge_v])), shape=(m_edges, n_nodes))
laplacian = (incidence.T @ incidence).tocsr()
print(f'{n_nodes} subgraph boards, {m_edges} edges; {time.time()-t0:.0f}s', flush=True)
# Correctness: unit weights must reproduce the assignment symmetric difference h.
for k in range(min(50, len(A))):
    assert geodesic(subgraph(A[k], B[k]), lambda c: np.zeros(len(c)), 0) == h[k]


# 3-point Gauss-Legendre on [0,1]: exact for polynomials of degree <= 5 along the edge.
GAUSS = ((.5-.5*np.sqrt(.6), 5/18), (.5, 8/18), (.5+.5*np.sqrt(.6), 5/18))


def hodge(model, y=None):
    """Graph Hodge decomposition (Jiang-Lim-Yao-Ye 2011) of the field's edge work.
    W_e = -int_0^1 F(x_u + t(x_v - x_u))·(x_v - x_u) dt (3-point Gauss-Legendre) equals
    E(v) - E(u) for a conservative field; phi = argmin |D phi - W| solves L phi = D^T W.
    Returns phi and the non-gradient (curl + harmonic + quadrature) fraction |W - D phi|/|W|."""
    work = []
    for chunk in np.array_split(np.arange(m_edges), max(1, m_edges//65536)):
        base = onehot(decode(edge_small[chunk]))
        blank = torch.from_numpy(edge_cell[chunk]*5)
        digit = blank+torch.from_numpy(edge_digit[chunk])
        rows = torch.arange(len(chunk))
        w = torch.zeros(len(chunk))
        for t, weight in GAUSS:  # segment from blank (slot 0) to the added digit
            x = base.clone()
            x[rows, blank], x[rows, digit] = 1-t, t
            f = field(model, x, y)
            w -= weight*(f[rows, digit]-f[rows, blank])
        work.append(w.numpy())
    work = np.concatenate(work).astype(np.float64)
    phi, info = cg(laplacian, incidence.T @ work, rtol=1e-10, maxiter=20000)
    assert info == 0, info
    return phi-phi.mean(), float(np.linalg.norm(work-incidence @ phi)/np.linalg.norm(work))


def standardized(raw_on_needed):
    """Ê = (E - mean)/sd over all subgraph boards: geodesics invariant to E -> aE + c, a > 0."""
    z = (raw_on_needed-raw_on_needed.mean())/raw_on_needed.std()
    return lambda codes: z[np.searchsorted(needed, codes)]


needed_boards = decode(needed)
energies = {'oracle': standardized(-solvedness(needed_boards))}
objective_rows = []
held = {s: np.unique(A[split == s] @ P5) for s in ('id', 'shift')}
for seed in SEEDS:
    for ebm, arms in VARIANTS.items():
        for arm in arms:
            name = f'{ebm}/{arm}/seed{seed}'
            model = fit(seed, ebm, arm, config_for(ebm))
            # Conditional base EqM's landscape: the field conditioned on the most-solved bin.
            phi, nonconservative = hodge(model, N_CLASSES-1 if arm == 'conditional' else None)
            raw = phi if ebm == 'none' else raw_energy(model, needed_boards)
            energies[name] = standardized(raw)
            if arm == 'eqm_only':  # registered secondary: is the unlabeled geometry reversed?
                energies[name+'/flipped'] = standardized(-raw)
            score = objective_score(model, ebm, arm, val)
            val_rho = None if score is None else float(spearmanr(score, u_val)[0])
            row = dict(energy=name, config=config_for(ebm), val_rho=val_rho,
                       gate_passed=None if val_rho is None else gate(arm, val_rho),
                       nonconservative_fraction=nonconservative)
            for s, codes in held.items():  # landscape energy's ordering of held-out anchors
                row[f'{s}_rho'] = float(spearmanr(-energies[name](codes), solvedness(decode(codes)))[0])
            objective_rows.append(row)
            print(json.dumps(row), f'{time.time()-t0:.0f}s', flush=True)

# ---- Landscape distances -----------------------------------------------------------
dist = {(name, beta): np.empty(len(A)) for name in energies for beta in BETAS}
for k, (a, b) in enumerate(zip(A, B)):
    graph = subgraph(a, b)
    for name, energy in energies.items():
        for beta in BETAS:
            dist[name, beta][k] = geodesic(graph, energy, beta)
print(f'geodesics done; {time.time()-t0:.0f}s', flush=True)


def partial_rho(x, y, z):
    """Spearman(x, y | z): Pearson correlation of rank residuals after regressing on rank(z)."""
    Z = np.c_[np.ones(len(z)), rankdata(z)]
    res = lambda v: (r := rankdata(v))-Z @ np.linalg.lstsq(Z, r, rcond=None)[0]
    rx, ry = res(x), res(y)
    return float(rx @ ry/np.sqrt((rx @ rx)*(ry @ ry))) if rx.any() and ry.any() else np.nan


def stratified_rho(d, idx, control):
    """Pair-weighted mean within strata of equal h, so input-space distance (constant in a
    stratum) cannot score. control=True also partials out the per-board label difference,
    so only relational information beyond the training objective can score."""
    num = den = 0.
    for v in np.unique(h[idx]):
        m = idx[h[idx] == v]
        if len(m) >= MIN_STRATUM and np.ptp(d[m]) > 0 and np.ptp(d_c[m]) > 0:
            r = partial_rho(d[m], d_c[m], label_diff[m]) if control else spearmanr(d[m], d_c[m])[0]
            if np.isfinite(r):
                num += len(m)*r
                den += len(m)
    return num/den if den else np.nan


boot = np.random.default_rng(20261119)
landscape_rows = []
for s in ('id', 'shift'):
    groups = [np.flatnonzero(anchor_id == a) for a in np.unique(anchor_id[split == s])]
    idx = np.concatenate(groups)
    reps = [np.concatenate([groups[g] for g in boot.integers(len(groups), size=len(groups))]) for _ in range(N_BOOT)]
    candidates = {('label_diff', None): label_diff, **{(n, beta): d for (n, beta), d in dist.items()}}
    for (name, beta), d in candidates.items():
        row = dict(split=s, energy=name, beta=beta, rho=stratified_rho(d, idx, False),
                   partial_rho=stratified_rho(d, idx, True))  # partial_rho is the primary endpoint
        if beta in (None, PRIMARY_BETA):  # cluster (anchor) bootstrap for the primary comparison
            for key, control in (('rho', False), ('partial_rho', True)):
                row[key+'_ci95'] = np.nanpercentile([stratified_rho(d, r, control) for r in reps], [2.5, 97.5]).tolist()
        landscape_rows.append(row)
        print(json.dumps(row), flush=True)

if SMOKE:
    print(f'SMOKE OK; nothing written; {time.time()-t0:.0f}s')
    sys.exit()
store = {'pairs/anchor': A, 'pairs/partner': B, 'pairs/split': split, 'pairs/anchor_id': anchor_id,
         'pairs/jaccard': jaccard, 'pairs/h': h, 'pairs/label_diff': label_diff,
         **{f'dist/{n}/beta{beta:g}': d for (n, beta), d in dist.items()},
         'source/python': np.frombuffer(Path(__file__).read_bytes(), np.uint8),
         'metadata/json': np.array(json.dumps(dict(
             canonical_commit=CANONICAL_COMMIT, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             batch=BATCH, tuning=json.loads(TUNING.read_text()), gate=GATE, n_classes=N_CLASSES,
             bin_ceiling=BIN_CEILING, betas=BETAS, primary_beta=PRIMARY_BETA,
             train_k=list(TRAIN_K), shift_k=list(SHIFT_K), n_train=len(train), n_pairs=len(A),
             objective=objective_rows, landscape=landscape_rows, seconds=time.time()-t0)))}
np.savez_compressed(DEST, **store)
print(f'wrote {DEST}')
