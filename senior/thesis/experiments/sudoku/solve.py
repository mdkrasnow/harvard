"""§42 (S5): Sudoku solving with the S4 energies. No training: final EMA weights of the S4 runs.

Greedy completion (primary): from a puzzle, repeatedly take the one-digit addition of lowest model
energy until all 16 cells are filled; success = the grid is in S(puzzle). Continuous descent
(secondary): the canonical sampler with the clue cells clamped. Baselines by rollout: random,
local-rules, oracle.

    python solve.py --self-test                      # gates; no model
    python solve.py --smoke CKPTS DATA               # 1 model, 100 puzzles, both methods; writes nothing
    python solve.py --run CKPTS DATA CACHE           # all models -> solve-results.json
    python solve.py --diagnose CKPTS DATA            # post hoc: per-step ranking at k = 3–15 -> solve-diagnose.json
CKPTS holds <run>/ckpt-0200000.pt; DATA holds s4-data.npz; CACHE keeps per-model results across restarts.
"""
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import fit
from landscape import holm
import sudoku

HERE = Path(__file__).resolve().parent
OUT = HERE/'solve-results.json'
GREEDY_RUNS = [f'{k}-eqm_only-{z}-s{s}' for k in ('direct', 'dot') for z in ('S', 'M') for s in (0, 1)] + \
              [f'direct-supervised-{z}-s0' for z in ('S', 'M')]
CONTINUOUS_RUNS = GREEDY_RUNS+['none-eqm_only-S-s0', 'fm-fm-S-s0']
ROLLOUTS, BOOT, BOOT_SEED, GD_PER_K = 32, 2000, 20261125, 150
CELL, DIGIT = np.arange(64)//4, np.arange(64) % 4+1  # addition j writes DIGIT[j] into CELL[j]
_r, _c = np.arange(16)//4, np.arange(16) % 4
PEER = ((_r[:, None] == _r) | (_c[:, None] == _c) | ((_r[:, None]//2 == _r//2) & (_c[:, None]//2 == _c//2))) & ~np.eye(16, dtype=bool)


def solvable(B):
    return sudoku.popcount(sudoku.completions(B)) > 0


def children(B):
    """All 64 one-digit additions of each board, (N, 64, 16), and which of them fill a blank cell."""
    C = np.repeat(B[:, None], 64, 1)
    C[:, np.arange(64), CELL] = DIGIT
    return C, B[:, CELL] == 0


def legal(B):
    """(N, 64): the added digit conflicts with no filled peer (row, column, box)."""
    conflict = np.stack([((B == d).astype(np.int32) @ PEER) > 0 for d in range(1, 5)], -1)  # (N, cell, digit)
    return ~conflict.reshape(len(B), 64)


def complete(P, pick):
    """Fill each puzzle one cell at a time. pick(B, C, open_) -> addition index per board (−1 = dead end).
    Returns success, first-error step (0 = never left S ≠ ∅), solvable when 10 cells were filled (NaN if k ≥ 10)."""
    B, n = P.copy(), len(P)
    alive, first_err, at10, step = np.ones(n, bool), np.zeros(n, int), np.full(n, np.nan), 0
    while len(go := np.flatnonzero(alive & (B == 0).any(1))):
        step += 1
        C, open_ = children(B[go])
        j = pick(B[go], C, open_)
        alive[go[j < 0]] = False
        keep = j >= 0
        g = go[keep]
        B[g] = C[keep, j[keep]]
        s = solvable(B[g])
        first_err[g[(first_err[g] == 0) & ~s]] = step
        ten = (B[g] > 0).sum(1) == 10
        at10[g[ten]] = s[ten]
    at10[((P > 0).sum(1) < 10) & np.isnan(at10)] = False  # dead end before 10 cells
    return alive & (B > 0).all(1) & solvable(B), first_err, at10


def rule_pick(rule, rng):
    def pick(B, C, open_):
        ok = open_ & legal(B) if rule == 'local' else open_.copy()
        if rule == 'oracle':
            ok[open_] = solvable(C[open_])
        r = np.where(ok, rng.random(ok.shape), -1.)
        return np.where(ok.any(1), r.argmax(1), -1)
    return pick


def greedy_pick(energy_fn, first):
    """Lowest-energy addition (first index on ties). Records (E, validity) of the first step in `first`."""
    def pick(B, C, open_):
        E = np.full(open_.shape, np.inf)
        E[open_] = energy_fn(C[open_])
        if not first:
            V = np.zeros(open_.shape, bool)
            V[open_] = solvable(C[open_])
            first.extend([E, V, open_])
        return E.argmin(1)
    return pick


def auroc(E, V, open_):
    """Per board: P(E(valid child) < E(invalid child)), ties ½; NaN without both kinds."""
    out = np.full(len(E), np.nan)
    for i in range(len(E)):
        a, b = E[i, open_[i] & V[i]], E[i, open_[i] & ~V[i]]
        if len(a) and len(b):
            out[i] = np.mean(a[:, None] < b[None])+0.5*np.mean(a[:, None] == b[None])
    return out


def greedy(P, energy_fn):
    first = []
    success, first_err, at10 = complete(P, greedy_pick(energy_fn, first))
    return dict(success=success, first_err=first_err, at10=at10, auroc=auroc(*first))


def rollouts(P, rule, seed, R=ROLLOUTS):
    """R independent rollouts per puzzle; per-puzzle means."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(R):
        s, f, a = complete(P, rule_pick(rule, rng))
        out.append((s, f, a))
    s, f, a = (np.stack(x) for x in zip(*out))
    return dict(success=s.mean(0), first_err=np.where(f > 0, f, np.nan), at10=a.mean(0))


def exact_success(b, rule):
    """Brute force: the exact success probability of a random / local-rules rollout from board b."""
    @lru_cache(None)
    def f(key):
        x = np.frombuffer(key, np.int8)[None]
        if (x > 0).all():
            return float(solvable(x)[0])
        C, open_ = children(x)
        ok = open_[0] & (legal(x)[0] if rule == 'local' else True)
        return float(np.mean([f(C[0, j].tobytes()) for j in np.flatnonzero(ok)])) if ok.any() else 0.
    return f(b.astype(np.int8).tobytes())


def exact_energy(sign):
    """Handcrafted energies on boards: sign·u on solvable boards, +∞ on contradictions (sign −1: −u; +1: the
    exact density energy, u = −log p + const within k)."""
    def e(B):
        n = sudoku.popcount(sudoku.completions(B))
        return np.where(n > 0, sign*np.log(288/np.maximum(n, 1)), np.inf)
    return e


def self_test():
    rng = np.random.default_rng(0)
    P = sudoku.sample(rng, 300, range(3, 11))
    assert np.allclose(rollouts(P, 'oracle', 1, R=4)['success'], 1), 'oracle must solve every puzzle'
    for sign in (-1, 1):
        assert greedy(P, exact_energy(sign))['success'].all(), f'greedy on handcrafted energy {sign:+d}·u failed'
    anti = lambda B: np.where(solvable(B), 1., 0.)  # contradictions lowest: must never solve
    assert not greedy(P, anti)['success'].any()
    r = greedy(P[:50], exact_energy(1))
    assert np.nanmin(r['auroc']) == 1 and (r['first_err'] == 0).all()
    small, R = sudoku.sample(rng, 12, [12]), 4000
    for rule in ('random', 'local'):
        exact = np.array([exact_success(b, rule) for b in small])
        mc = rollouts(np.repeat(small, R, 0), rule, 2, R=1)['success'].reshape(12, R).mean(1)
        tol = 5*np.sqrt(exact*(1-exact)/R)+1e-12
        assert (np.abs(mc-exact) <= tol).all(), (rule, exact, mc)
        print(f'{rule}: exact {np.round(exact, 3)}\n{"":>{len(rule)+2}}MC    {np.round(mc, 3)}')
    print('PASS: oracle 100%; greedy on −u and on the exact density energy 100%; anti-energy 0%; random and '
          'local-rules rollouts match brute force.')


def diagnose(energy_fn, n=300, seed=4242):
    """Post hoc (§42 outcome): one greedy step on sampler boards (uniform grid, k uniform cells kept, so always
    solvable) at each k = 3..15. top1_valid(k) is the chance a greedy step from such a board stays solvable;
    auroc_legal restricts to additions that break no local rule (global consistency only)."""
    rng, out = np.random.default_rng(seed), {}
    for k in range(3, 16):
        B = sudoku.sample(rng, n, [k])
        C, open_ = children(B)
        E = np.full(open_.shape, np.inf)
        E[open_] = energy_fn(C[open_])
        V = np.zeros(open_.shape, bool)
        V[open_] = solvable(C[open_])
        L = legal(B) & open_
        j = E.argmin(1)
        top_valid, top_legal = V[np.arange(n), j], L[np.arange(n), j]
        out[k] = dict(top1_valid=float(top_valid.mean()), auroc=float(np.nanmean(auroc(E, V, open_))),
                      auroc_legal=float(np.nanmean(auroc(E, V, L))) if (L & ~V).any() else None,
                      wrong_top1_breaks_local_rule=float(np.mean(~top_legal[~top_valid])) if (~top_valid).any() else None,
                      parent_energy=float(energy_fn(B).mean()))
    return out


# ---- Models --------------------------------------------------------------------------------------
def device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def load(ckpts, run):
    kind, _, size, _ = run.split('-')
    depth, width = fit.S4_SIZES[size]
    path = Path(ckpts)/run/f'ckpt-{fit.S4_STEPS:07d}.pt'
    state = torch.load(path, weights_only=False, map_location='cpu')
    assert state['step'] == fit.S4_STEPS, (path, state['step'])
    model = fit.make(kind, depth, width, 0, num_heads=max(1, width//64))
    model.load_state_dict(state['ema'])
    return model.to(device()).eval(), kind


def puzzles(data):
    """R2-dev ∪ sparse-dev, deduplicated by code; and the fixed continuous-descent subset."""
    codes = np.unique(np.concatenate([data.dev['R2-dev'] @ sudoku.P5, data.dev['sparse-dev'] @ sudoku.P5]))
    P = sudoku.decode(codes)
    k = (P > 0).sum(1)
    r = np.random.default_rng(BOOT_SEED)
    sub = np.sort(np.concatenate([r.permutation(np.flatnonzero(k == v))[:GD_PER_K] for v in range(3, 11)]))
    assert len(sub) == 8*GD_PER_K
    return P, sub


def continuous(model, kind, P, data, seed=0):
    D = fit.sample_boards(model, kind, data.mu, data.sd, len(P), seed, chunk=600, clamp=P)
    assert (D[P > 0] == P[P > 0]).all(), 'clamped clue cells moved'
    blank = P == 0
    filled = blank & (D > 0)
    i, c = np.nonzero(filled)
    one = P[i].copy()
    one[np.arange(len(i)), c] = D[i, c]
    correct = np.zeros(P.shape, bool)
    correct[i, c] = solvable(one)
    ok = solvable(D)
    return dict(filled=filled.sum(1)/blank.sum(1), correct=correct.sum(1)/np.maximum(filled.sum(1), 1),
                n_filled=filled.sum(1), solvable=ok, solved=ok & (D > 0).all(1))


def model_results(ckpts, run, P, sub, data, n=None):
    model, kind = load(ckpts, run)
    out, t0 = {}, time.perf_counter()
    if run in GREEDY_RUNS:
        Pg = P if n is None else P[:n]
        out.update({f'g_{k}': v for k, v in greedy(Pg, lambda B: fit.board_energy(model, B, data.mu, data.sd)).items()})
        out['greedy_s'] = time.perf_counter()-t0
    t1 = time.perf_counter()
    out.update({f'c_{k}': v for k, v in continuous(model, kind, P[sub] if n is None else P[sub][:n], data).items()})
    out['continuous_s'] = time.perf_counter()-t1
    return out


# ---- Summaries and statistics ---------------------------------------------------------------------
def summary(x, P, weights=None):
    """Mean overall, by clue count, and by unique vs multi-solution (NaNs skipped)."""
    k, uniq = (P > 0).sum(1), sudoku.popcount(sudoku.completions(P)) == 1
    m = lambda s: float(np.nanmean(x[s])) if np.isfinite(x[s]).any() else None
    return dict(all=m(slice(None)), by_k={int(v): m(k == v) for v in np.unique(k)}, unique=m(uniq), multi=m(~uniq))


def boot_diff(d, idx):
    """Mean of d with a paired-bootstrap 95% CI and two-sided normal p (as landscape.paired_z)."""
    from scipy.stats import norm
    reps = d[idx].mean(1)
    sd = reps.std()
    z = d.mean()/sd if sd > 0 else 0.
    return dict(diff=float(d.mean()), ci=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                p=float(2*norm.sf(abs(z))))


def analyze(R, base, P, sub):
    idx = np.random.default_rng(BOOT_SEED).integers(len(P), size=(BOOT, len(P)))
    res = dict(n_puzzles=len(P), n_continuous=len(sub),
               counts=dict(by_k={int(v): int(c) for v, c in zip(*np.unique((P > 0).sum(1), return_counts=True))},
                           unique=int((sudoku.popcount(sudoku.completions(P)) == 1).sum())),
               baselines={}, greedy={}, continuous={})
    for rule, b in base.items():
        res['baselines'][rule] = dict(solve=summary(b['success'], P), first_error_step=float(np.nanmean(b['first_err'])),
                                      solvable_at_10=summary(b['at10'], P))
    for run, r in R.items():
        if 'g_success' in r:
            s = r['g_success'].astype(float)
            fe = np.where(r['g_first_err'] > 0, r['g_first_err'], np.nan)
            res['greedy'][run] = dict(solve=summary(s, P), auroc=summary(r['g_auroc'], P),
                                      first_error_step=float(np.nanmean(fe)) if np.isfinite(fe).any() else None,
                                      error_at_step_1=float(np.mean(r['g_first_err'] == 1)),
                                      solvable_at_10=summary(r['g_at10'], P), seconds=float(r['greedy_s']),
                                      per_puzzle=''.join('01'[int(v)] for v in r['g_success']))
        Ps = P[sub]
        res['continuous'][run] = {k: summary(r[f'c_{k}'].astype(float), Ps) for k in ('filled', 'correct', 'solvable', 'solved')}
        res['continuous'][run]['mean_filled_cells'] = float(r['c_n_filled'].mean())
        res['continuous'][run]['seconds'] = float(r['continuous_s'])
    vs = [dict(size=z, seed=sd, **boot_diff(R[f'direct-eqm_only-{z}-s{sd}']['g_success']-R[f'dot-eqm_only-{z}-s{sd}']['g_success'].astype(float), idx))
          for z in ('S', 'M') for sd in (0, 1)]
    signs = {np.sign(v['diff']) for v in vs}
    excl = all(v['ci'][0] > 0 or v['ci'][1] < 0 for v in vs)
    res['direct_vs_dot'] = dict(pairs=vs, verdict=('direct > dot' if signs == {1} else 'dot > direct') if len(signs) == 1 and excl and 0 not in signs
                                else 'tie')
    local = base['local']['success']
    rows = [dict(run=run, **boot_diff(R[run]['g_success']-local, idx)) for run in GREEDY_RUNS]
    for row, rej in zip(rows, holm(np.array([r['p'] for r in rows]))):
        row['holm_reject'] = bool(rej)
    res['vs_local_rules'] = rows
    beats = {arm: all(r['holm_reject'] and r['diff'] > 0 for r in rows if r['run'].startswith(f'{arm}-eqm_only')) for arm in ('direct', 'dot')}
    v = res['direct_vs_dot']['verdict']
    res['reading'] = ('direct > dot consistently: utility argument for direct' if v == 'direct > dot' else
                      'dot > direct consistently: evidence against direct on this task' if v == 'dot > direct' else
                      'tie, both beat local-rules: both energies learned the constraints' if all(beats.values()) else
                      'neither beats local-rules: no constraints beyond the local rules' if not any(beats.values()) else
                      f'tie; only {[a for a, b in beats.items() if b]} beats local-rules (not a registered reading)')
    res['beats_local_rules'] = beats
    return res


def main(ckpts, data_dir, cache):
    assert not OUT.exists(), 'refusing to overwrite'
    data = fit.S4Data(data_dir)
    P, sub = puzzles(data)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    print(len(P), 'puzzles;', len(sub), 'for continuous descent; device', device(), flush=True)
    base = {}
    for i, rule in enumerate(('random', 'local', 'oracle')):
        path = cache/f'baseline-{rule}.npz'
        if not path.exists():
            np.savez(path, **rollouts(P, rule, BOOT_SEED+i))
        base[rule] = dict(np.load(path))
        print(rule, f"solve {base[rule]['success'].mean():.3f}", flush=True)
    assert np.allclose(base['oracle']['success'], 1)
    R = {}
    for run in CONTINUOUS_RUNS:
        path = cache/f'{run}.npz'
        if not path.exists():
            out = model_results(ckpts, run, P, sub, data)
            np.savez(path.with_suffix('.tmp.npz'), **out)
            path.with_suffix('.tmp.npz').rename(path)
        R[run] = dict(np.load(path))
        r = R[run]
        g = f"greedy {r['g_success'].mean():.3f} auroc {np.nanmean(r['g_auroc']):.3f} ({float(r['greedy_s'])/60:.1f} min)" if 'g_success' in r else ''
        print(run, g, f"continuous filled {r['c_filled'].mean():.3f} solved {r['c_solved'].mean():.3f} ({float(r['continuous_s'])/60:.1f} min)", flush=True)
    res = analyze(R, base, P, sub)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(direct_vs_dot=res['direct_vs_dot'], reading=res['reading']), indent=1))


if __name__ == '__main__':
    if '--diagnose' in sys.argv:
        i = sys.argv.index('--diagnose')
        out, data = HERE/'solve-diagnose.json', fit.S4Data(sys.argv[i+2])
        assert not out.exists(), 'refusing to overwrite'
        res = {}
        for run in GREEDY_RUNS:
            model, _ = load(sys.argv[i+1], run)
            t0 = time.perf_counter()
            res[run] = diagnose(lambda B: fit.board_energy(model, B, data.mu, data.sd))
            print(run, f'{(time.perf_counter()-t0)/60:.1f} min', ' '.join(f"{k}:{v['top1_valid']:.2f}" for k, v in res[run].items()), flush=True)
        out.write_text(json.dumps(res, indent=1))
    elif '--self-test' in sys.argv:
        self_test()
    elif '--smoke' in sys.argv:
        i = sys.argv.index('--smoke')
        data = fit.S4Data(sys.argv[i+2])
        P, sub = puzzles(data)
        rng = np.random.default_rng(1)
        P, sub = P[rng.permutation(len(P))], rng.permutation(sub)  # 100 puzzles across clue counts
        r = model_results(sys.argv[i+1], 'direct-eqm_only-S-s0', P, sub, data, n=100)
        print(json.dumps({k: float(np.nanmean(v)) for k, v in r.items()}, indent=1))
    elif '--run' in sys.argv:
        i = sys.argv.index('--run')
        main(*sys.argv[i+1:i+4])
