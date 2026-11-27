"""Train canonical EqM variants, Flow Matching and an MLP on 4×4 Sudoku; evaluate the objective.

Every model sees a board as a 5×4×4 image (one-hot digits, channel-standardized on the training
pool): canonical EqM with patch_size=1 gives one token per cell. Recipe from upstream train.py:
AdamW (lr per §40, wd 0, default betas), no clipping, batch 256, EMA (copy-init), canonical
transport (Linear path, velocity target scaled by c(γ), uncond=True). Spec §40.

    python fit.py --bench          # Phase 2: per-step timings (CPU/MPS)
    python fit.py --lr-check       # Phase 2: lr 1e-4 vs 3e-4 on one configuration
    python fit.py --run            # Phase 3: the sweep -> fit-results.json, fit-states.pt
    python fit.py --smoke          # tiny version of --run; writes nothing
"""
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # deterministic cuBLAS; must precede CUDA init

import numpy as np
from scipy.stats import spearmanr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'models'))
from eqm import EqM, create_transport, mean_flat  # noqa: E402
import sudoku  # noqa: E402

torch.set_num_threads(1)  # small attention matmuls are overhead-bound: run one fit per core instead
BATCH, LOG288 = 256, float(np.log(288))
SUPERVISED_WEIGHT_EQM = 0.1  # combined = supervised + 0.1·EqM (the thesis's Scalar EqM objective)


# ---- Models ----------------------------------------------------------------------------
def make(kind, depth, width, seed, num_classes=1, num_heads=None, in_channels=5):
    """kind: direct | dot | l2 | none (canonical EqM ebm modes), fm (Flow Matching), mlp.
    num_heads: S3 used width/32; §41 uses canonical 64-dim heads (EqM-S: width 384, 6 heads).
    in_channels: 5 for Sudoku boards; 3 for Poelwijk genotypes (§43)."""
    torch.manual_seed(seed)
    if kind == 'mlp':  # S1–S2 continuity baseline: 80 → w → w → 1, SiLU
        return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(80, width), torch.nn.SiLU(),
                                   torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, 1))
    model = EqM(input_size=4, patch_size=1, in_channels=in_channels, hidden_size=width, depth=depth, num_heads=num_heads or width//32,
                class_dropout_prob=0.1, num_classes=num_classes, learn_sigma=True,
                uncond=kind != 'fm', ebm='none' if kind == 'fm' else kind)
    if kind == 'l2':  # zero readout is an exact stationary point of every l2 loss (G = 0 ⇒ ∇θ = 0)
        torch.nn.init.xavier_uniform_(model.final_layer.linear.weight)
    return model


def energy(model, x, y=None):
    """Scalar energy (low = more solved after supervised training). Not defined for none/fm."""
    if isinstance(model, torch.nn.Sequential):
        return model(x).squeeze(1)
    y = torch.zeros(len(x), dtype=torch.long, device=x.device) if y is None else y
    return model(x, torch.zeros(len(x), device=x.device), y, energy_only=True)


def field(model, x, y=None, t=None):
    """The model's sampling field at x (canonical forward). t: FM time (default 1 = data end)."""
    y = torch.zeros(len(x), dtype=torch.long, device=x.device) if y is None else y
    t = torch.ones(len(x), device=x.device) if t is None else t
    with torch.set_grad_enabled(getattr(model, 'ebm', 'none') != 'none'):  # as upstream sample_gd.py
        return model(x.detach(), t, y).detach()


# ---- Objectives ----------------------------------------------------------------------------
TRANSPORT = create_transport()  # upstream defaults: Linear path, velocity prediction


def loss(model, kind, objective, x, target, y):
    if objective == 'supervised':
        return (energy(model, x, y)+target).square().mean()
    if objective in ('eqm_only', 'conditional'):
        return TRANSPORT.training_losses(model, x, dict(y=y, train=True))['loss'].mean()
    if objective == 'combined':
        return (energy(model, x, y)+target).square().mean() + \
            SUPERVISED_WEIGHT_EQM*TRANSPORT.training_losses(model, x, dict(y=y, train=True))['loss'].mean()
    if objective == 'fm':  # standard flow-matching velocity target: the canonical path without c(γ)
        t, x0, x1 = TRANSPORT.sample(x)
        t, xt, ut = TRANSPORT.path_sampler.plan(t, x0, x1)
        return mean_flat((model(xt, t, y)-ut)**2).mean()
    raise ValueError(objective)


@torch.no_grad()
def update_ema(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.mul_(decay).add_(p.detach(), alpha=1-decay)


# ---- Data ----------------------------------------------------------------------------------
class Data:
    """Training pool (excluding S2 pair boards), dev sets, standardization and targets."""

    def __init__(self):
        s2 = sudoku.s2_pairs()
        self.pair_codes = np.union1d(s2['A'] @ sudoku.P5, s2['B'] @ sudoku.P5)
        train, self.dev = sudoku.pools(self.pair_codes)
        self.full_train = train
        self.mu = sudoku.onehot(train).mean((0, 2, 3), keepdims=True)
        self.sd = sudoku.onehot(train).std((0, 2, 3), keepdims=True)

    def x(self, B):
        return torch.from_numpy((sudoku.onehot(B)-self.mu)/self.sd)


def scc(u):
    n = np.rint(288/np.exp(u)).astype(int)
    return np.select([n == 1, n == 2, n <= 4, n <= 8, n <= 16], ['1', '2', '3-4', '5-8', '9-16'], '17+')


def metrics(uhat, u, B):
    """Stage 2 metrics. Ties: 'untied' = raw continuous predictions (ceiling = untied_ceiling);
    'rounded' = predictions snapped to the nearest attainable log(288/n) (ceiling 1)."""
    rounded = sudoku.ATTAINABLE[np.abs(uhat[:, None]-sudoku.ATTAINABLE[None]).argmin(1)]
    k, c = (B > 0).sum(1), scc(u)
    return dict(r2=float(1-np.sum((uhat-u)**2)/np.sum((u-u.mean())**2)), rmse=float(np.sqrt(np.mean((uhat-u)**2))),
                spearman_untied=float(spearmanr(uhat, u)[0]),
                untied_ceiling=float(spearmanr(u+1e-9*np.random.default_rng(0).random(len(u)), u)[0]),
                spearman_rounded=float(spearmanr(rounded, u)[0]),
                rmse_by_k={int(v): float(np.sqrt(np.mean((uhat-u)[k == v]**2))) for v in np.unique(k)},
                rmse_by_class={v: float(np.sqrt(np.mean((uhat-u)[c == v]**2))) for v in np.unique(c)})


@torch.no_grad()
def predict_u(model, x, sd_u, chunk=8192):
    """û = log 288 − E·sd_u (the model fits E = (log 288 − u)/sd_u)."""
    model.eval()
    return np.concatenate([LOG288-energy(model, x[i:i+chunk]).numpy()*sd_u for i in range(0, len(x), chunk)])


GD_STEPS, GD_STEPSIZE = 250, 0.003  # upstream sample_gd.py: --num-sampling-steps 250, paper GD step for EqM-B/2


def sample_boards(model, kind, mu, sd, n, seed, chunk=2048, clamp=None):
    """Generate n boards. EqM: upstream's GD sampler, x ← x + η·F(x) from x ~ N(0, I) (249 steps,
    t = 1 fed as upstream does; uncond models ignore it). FM: Euler on dx/dt = v(x, t), t: 0 → 1.
    Decode: undo the standardization, argmax over the 5 channels per cell (0 = blank).
    clamp: optional puzzles (n, 16) int8; their clue cells are held at the data after every step
    (FM: at the path interpolant t·x1 + (1 − t)·x0, the replacement method). §42."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    out = []
    for i in range(0, n, chunk):
        x = torch.randn(min(chunk, n-i), 5, 4, 4, generator=g).to(device)
        y = torch.zeros(len(x), dtype=torch.long, device=device)
        if clamp is not None:
            P = clamp[i:i+len(x)]
            x0, x1 = x, torch.from_numpy((sudoku.onehot(P)-mu)/sd).to(device)
            mask = torch.from_numpy(P.reshape(-1, 1, 4, 4) > 0).to(device)
            hold = lambda x, t: torch.where(mask, x1 if kind != 'fm' else t*x1+(1-t)*x0, x)
            x = hold(x, 0.)
        for s in range(GD_STEPS-1):
            if kind == 'fm':
                t = torch.full((len(x),), s/(GD_STEPS-1), device=device)
                x = x+field(model, x, y, t)/(GD_STEPS-1)
            else:
                x = x+GD_STEPSIZE*field(model, x, y)
            if clamp is not None:
                x = hold(x, (s+1)/(GD_STEPS-1))
        onehot = x.cpu().numpy()*sd+mu
        out.append(onehot.argmax(1).reshape(len(x), 16).astype(np.int8))
    return np.concatenate(out)


def sample_quality(B, train_codes=None):
    """Valid fraction (≥ 1 completion), clue-count TV distance to the sampler law (uniform on
    k = 4..10), and (if given) the fraction that copy a training board."""
    k = (B > 0).sum(1)
    valid = sudoku.popcount(sudoku.completions(B)) > 0
    p = np.bincount(k, minlength=17)/len(k)
    q = np.zeros(17)
    q[4:11] = 1/7
    row = dict(n=len(B), valid=float(valid.mean()), k_tv=float(0.5*np.abs(p-q).sum()),
               k_hist={int(v): float(p[v]) for v in np.flatnonzero(p)})
    if train_codes is not None:
        row['copies_train'] = float(np.isin(B.astype(np.int64) @ sudoku.P5, train_codes).mean())
    return row


def benchmark():
    """Phase 2: seconds per training step on CPU and MPS, and inference boards/s."""
    data = Data()
    B = data.full_train[:4096]
    x = data.x(B)
    u = sudoku.solvedness(B)
    target = torch.tensor((u-LOG288)/u.std(), dtype=torch.float32)
    y = torch.zeros(BATCH, dtype=torch.long)
    devices = ['cpu']+(['mps'] if torch.backends.mps.is_available() else [])
    rows = []
    for depth in (2, 4, 6):
        for width in (128, 256):
            for kind, objective in (('direct', 'supervised'), ('direct', 'combined'), ('direct', 'eqm_only'),
                                    ('dot', 'combined'), ('l2', 'combined'), ('none', 'eqm_only'), ('fm', 'fm')):
                for device in devices:
                    torch.manual_seed(0)
                    model = make(kind, depth, width, 0).to(device).train()
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
                    times = []
                    for step in range(8):
                        i = torch.randint(len(x), (BATCH,))
                        xb, tb, yb = x[i].to(device), target[i].to(device), y.to(device)
                        t0 = time.perf_counter()
                        l = loss(model, kind, objective, xb, tb, yb)
                        opt.zero_grad()
                        l.backward()
                        opt.step()
                        if device == 'mps':
                            torch.mps.synchronize()
                        times.append(time.perf_counter()-t0)
                    rows.append(dict(depth=depth, width=width, kind=kind, objective=objective, device=device,
                                     params=sum(p.numel() for p in model.parameters()), s_per_step=float(np.median(times[3:]))))
                    print(json.dumps(rows[-1]), flush=True)
    model = make('direct', 4, 256, 0).eval()  # inference throughput for Phase 4 (1.13M boards)
    xb = data.x(data.full_train[:16384])
    t0 = time.perf_counter()
    predict_u(model, xb, 1.0)
    print(json.dumps(dict(inference='direct d4 w256 cpu', boards_per_s=len(xb)/(time.perf_counter()-t0))), flush=True)


# ---- One fit ---------------------------------------------------------------------------------
def train_fit(data, kind, objective, depth, width, n_train, seed, steps, lr, ema_decay, evals):
    """Train one model; evaluate EMA and raw weights at each step in evals. Returns (record, EMA state)."""
    B = data.full_train[:n_train]
    u = sudoku.solvedness(B)
    sd_u = float(u.std())
    x = data.x(B)
    target = torch.tensor((u-LOG288)/sd_u, dtype=torch.float32)
    edges = np.unique(np.quantile(u, np.linspace(0, 1, 9)[1:-1]))  # conditional: 8 quantile bins, merged on ties
    labels = torch.from_numpy(np.searchsorted(edges, u, side='right')) if objective == 'conditional' else torch.zeros(len(u), dtype=torch.long)
    model = make(kind, depth, width, seed, num_classes=len(edges)+1 if objective == 'conditional' else 1)
    ema = copy.deepcopy(model).requires_grad_(False)  # upstream: EMA initialized as an exact copy
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    draws = np.random.default_rng(seed)
    torch.manual_seed(seed)
    record = dict(kind=kind, objective=objective, depth=depth, width=width, n_train=n_train, seed=seed, lr=lr,
                  ema_decay=ema_decay, steps=steps, params=sum(p.numel() for p in model.parameters()), evals=[])
    t0 = time.perf_counter()
    for step in range(1, steps+1):
        model.train()
        i = torch.from_numpy(draws.integers(len(x), size=BATCH))
        l = loss(model, kind, objective, x[i], target[i], labels[i])
        assert torch.isfinite(l), (kind, objective, step)
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        update_ema(ema, model, ema_decay)
        if step in evals:
            row = dict(step=step, seconds=round(time.perf_counter()-t0, 1), loss=float(l))
            for tag, net in (('ema', ema), ('raw', model)):
                row[tag] = evaluate(net, kind, objective, data, B[:8000], u[:8000], sd_u, edges, u, labels)
            record['evals'].append(row)
            print(json.dumps(dict(fit=name_of(record), step=step, seconds=row['seconds'],
                                  ema_R1=row['ema'].get('R1-dev', {}).get('r2'), raw_R1=row['raw'].get('R1-dev', {}).get('r2'))), flush=True)
    meta = dict(sd_u=sd_u, edges=edges.tolist())
    return record, dict(raw={k: v.clone() for k, v in model.state_dict().items()},
                        ema={k: v.clone() for k, v in ema.state_dict().items()}, **meta)


def evaluate(net, kind, objective, data, B_train, u_train, sd_u, edges, u_all, labels_all):
    """Objective metrics on train and dev sets. Energy arms: û from E. Conditional: the class whose
    field has the board closest to equilibrium, mapped to that class's mean training u."""
    net.eval()
    sets = {'train': (B_train, u_train), **{k: (v, sudoku.solvedness(v)) for k, v in data.dev.items()}}
    out = {}
    for name, (B, u) in sets.items():
        x = data.x(B)
        if objective == 'conditional':
            norms = torch.stack([torch.cat([field(net, x[i:i+4096], torch.full((len(x[i:i+4096]),), c)).flatten(1).norm(dim=1)
                                            for i in range(0, len(x), 4096)]) for c in range(len(edges)+1)], 1)
            bin_u = np.array([u_all[labels_all.numpy() == c].mean() for c in range(len(edges)+1)])
            out[name] = metrics(bin_u[norms.argmin(1).numpy()], u, B)
        elif kind in ('none', 'fm'):
            return {}  # no per-board objective
        else:
            out[name] = metrics(predict_u(net, x, sd_u), u, B)  # eqm_only: descriptive (energy has free scale/offset)
    return out


def name_of(r):
    return f"{r['kind']}/{r['objective']}/d{r['depth']}w{r['width']}/n{r['n_train']}/s{r['seed']}"


# ---- Parallel runner: one single-thread fit per worker ----------------------------------------
def _init(data):
    global _DATA
    torch.set_num_threads(1)
    _DATA = data


def _worker(job):
    return train_fit(_DATA, **job)


def run_jobs(data, jobs, results_path, states_path, processes=7):
    """Run fits in parallel; rewrite this run's results/states after each completed fit.
    spawn, not fork: forking after PyTorch/Accelerate initialization deadlocks on macOS."""
    import multiprocessing as mp
    records, states = [], {'_standardization': dict(mu=data.mu, sd=data.sd)}
    with mp.get_context('spawn').Pool(processes, initializer=_init, initargs=(data,), maxtasksperchild=1) as pool:
        for record, state in pool.imap_unordered(_worker, jobs):
            records.append(record)
            states[name_of(record)] = state
            if results_path:
                results_path.write_text(json.dumps(records, indent=1))
                torch.save(states, states_path)
            print('DONE', name_of(record), f'{len(records)}/{len(jobs)}', flush=True)
    return records



# ---- Landscape inputs: energies on boards, edge work along add-a-clue edges ------------------
GAUSS = ((.5-.5*np.sqrt(.6), 5/18), (.5, 8/18), (.5+.5*np.sqrt(.6), 5/18))  # 3-point Gauss–Legendre on [0, 1]
FM_T = 0.9  # Flow Matching velocity read near the data end (§40; a single t is a stated limitation)


def board_energy(model, B, mu, sd, chunk=8192):
    """Raw energy of a scalar-energy model on boards (device-aware)."""
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        return np.concatenate([energy(model, torch.from_numpy((sudoku.onehot(B[i:i+chunk])-mu)/sd).to(device)).float().cpu().numpy()
                               for i in range(0, len(B), chunk)])


def edge_work(model, kind, small, cell, digit, mu, sd, chunk=8192):
    """Edge work W_e = −∫₀¹ F(x(t))·dx/dt dt (3-point Gauss–Legendre) along add-a-clue edges, from the
    smaller board to the larger: blank channel 1 → 0, digit channel 0 → 1, in standardized coordinates."""
    model.eval()
    device = next(model.parameters()).device
    out = np.zeros(len(small))
    for i in range(0, len(small), chunk):
        s, c, d = small[i:i+chunk], cell[i:i+chunk], digit[i:i+chunk]
        base = sudoku.onehot(sudoku.decode(s))
        r, rr, cc = np.arange(len(s)), c//4, c % 4
        step = np.zeros_like(base)
        step[r, 0, rr, cc], step[r, d, rr, cc] = -1, 1
        dx = step/sd
        w = np.zeros(len(s))
        for t, weight in GAUSS:
            x = torch.from_numpy((base+t*step-mu)/sd).to(device)
            tt = torch.full((len(s),), FM_T if kind == 'fm' else 0., device=device)
            w -= weight*(field(model, x, t=tt).float().cpu().numpy()*dx).sum((1, 2, 3))
        out[i:i+chunk] = w
    return out


# ---- §41 (S4): scaled runs on GPU, resumable under preemption -----------------------------------
S4_SIZES = {'S': (12, 384), 'M': (6, 256)}  # (depth, width): canonical EqM-S, and a mid size; 64-dim heads
S4_ARMS = (('dot', 'eqm_only'), ('direct', 'eqm_only'), ('none', 'eqm_only'), ('fm', 'fm'), ('direct', 'supervised'))
S4_GRID = [dict(kind=k, objective=o, size=z, seed=sd) for z in ('S', 'M') for sd in (0, 1) for k, o in S4_ARMS]
S4_STEPS, S4_EVALS = 200000, (5000, 10000, 25000, 50000, 100000, 200000)
S4_LR, S4_EMA, CKPT_SECONDS = 1e-4, 0.9999, 600  # canonical lr and EMA (§41)


def s4_name(c):
    return f"{c['kind']}-{c['objective']}-{c['size']}-s{c['seed']}"


class S4Data:
    """Prepared inputs (fit.py --s4-prepare): training pool, standardization, dev sets, pair graphs."""

    def __init__(self, root):
        with np.load(Path(root)/'s4-data.npz') as z:
            d = {k: z[k] for k in z.files}
        self.pool, self.sd_u = d['pool'], float(d['sd_u'])
        self.mu, self.sd = d['mu'].astype(np.float32), d['sd'].astype(np.float32)  # S3's float32 convention
        self.dev = {k[4:]: v for k, v in d.items() if k.startswith('dev/')}
        self.pool_codes = np.unique(self.pool @ sudoku.P5)
        self.graphs = {}
        with np.load(Path(root)/'s4-graphs.npz') as z:
            for k in z.files:
                g, field_ = k.split('/')
                self.graphs.setdefault(g, {})[field_] = z[k]

    def x(self, B):
        return torch.from_numpy((sudoku.onehot(B)-self.mu)/self.sd)


def _newest_checkpoint(run_dir):
    """Newest loadable checkpoint by mtime (names do not sort reliably; a torn write never parses)."""
    for path in sorted(run_dir.glob('ckpt-*.pt'), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            state = torch.load(path, weights_only=False, map_location='cpu')
            if 'step' in state:
                return state
        except Exception as error:  # a checkpoint torn by a kill: skip to the previous one
            print(f'skipping unreadable checkpoint {path.name}: {error!r}', flush=True)
    return None


def _save_checkpoint(run_dir, step, model, ema, opt, draws):
    state = dict(step=step, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                 draws=draws.bit_generator.state, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    tmp = run_dir/f'.ckpt-{step:07d}.pt.tmp'
    torch.save(state, tmp)
    os.replace(tmp, run_dir/f'ckpt-{step:07d}.pt')  # atomic: a reader sees the old file or the whole new one
    for old in sorted(run_dir.glob('ckpt-*.pt'), key=lambda q: q.stat().st_mtime)[:-2]:
        old.unlink()  # keep the newest two


EVAL_BLOCK = 1_000_000  # edge-work block (≈ 2.4 min for EqM-S on an A100): the unit of eval progress kept across preemption


def _blocked(fn, n, cache, block=EVAL_BLOCK):
    """fn(lo, hi) -> float32 array, computed block by block; each block is saved atomically under cache
    and reused, so an evaluation preempted part-way resumes instead of restarting (results identical)."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for lo in range(0, n, block):
        path = cache/f'{lo:09d}.npy'
        if path.exists():
            parts.append(np.load(path))
            continue
        part = fn(lo, min(n, lo+block)).astype(np.float32)
        with open(cache/f'.{lo:09d}.npy.tmp', 'wb') as f:
            np.save(f, part)
        os.replace(cache/f'.{lo:09d}.npy.tmp', path)
        parts.append(part)
    return np.concatenate(parts)


def s4_evaluate(net, cfg, data, B_train, cache):
    """Per-eval outputs: objective metrics (supervised), sample quality (label-free), and the landscape
    inputs on the S2 and S3b union graphs: energies (scalar-energy arms) or edge work (none, FM).
    Landscape inputs are computed in resumable blocks under cache."""
    kind, objective = cfg['kind'], cfg['objective']
    metrics_, arrays = {}, {}
    if objective == 'supervised':
        device = next(net.parameters()).device
        for name, B in {'train': B_train, **data.dev}.items():
            x = data.x(B).to(device)
            with torch.no_grad():
                E = np.concatenate([energy(net.eval(), x[i:i+8192]).float().cpu().numpy() for i in range(0, len(x), 8192)])
            metrics_[name] = metrics(LOG288-E*data.sd_u, sudoku.solvedness(B), B)
    else:
        metrics_['samples'] = sample_quality(sample_boards(net, kind, data.mu, data.sd, 4096, 0), data.pool_codes)
    for g, graph in data.graphs.items():
        if kind in ('none', 'fm'):
            keys = graph['edge_keys']
            arrays[f'{g}/work'] = _blocked(lambda lo, hi: edge_work(net, kind, keys[lo:hi]//80, (keys[lo:hi] % 80)//5, keys[lo:hi] % 5,
                                                                     data.mu, data.sd), len(keys), cache/f'{g}-work')
        else:
            needed = graph['needed']
            arrays[f'{g}/energy'] = _blocked(lambda lo, hi: board_energy(net, sudoku.decode(needed[lo:hi]), data.mu, data.sd),
                                             len(needed), cache/f'{g}-energy')
    return metrics_, arrays


def train_run(cfg, data, run_dir, device, steps=S4_STEPS, evals=S4_EVALS, stop_at=None, evaluate=True):
    """One §41 run, resumable: atomic checkpoints every CKPT_SECONDS and on SIGTERM/SIGUSR1 (model, EMA,
    optimizer, step, every RNG state, and the sampler position); resumes from the run's own newest
    checkpoint; writes evals/step-*.npz, appends evals.jsonl, and marks DONE. stop_at simulates a
    preemption signal arriving at that step (resume-equivalence test)."""
    run_dir = Path(run_dir)
    (run_dir/'evals').mkdir(parents=True, exist_ok=True)
    if (run_dir/'DONE').exists():
        print('already DONE', run_dir.name, flush=True)
        return
    _gpu_settings()
    kind, objective, seed = cfg['kind'], cfg['objective'], cfg['seed']
    depth, width = S4_SIZES[cfg['size']] if cfg['size'] in S4_SIZES else cfg['size']
    model = make(kind, depth, width, seed, num_heads=max(1, width//64)).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=S4_LR, weight_decay=0)
    draws, step = np.random.default_rng(seed), 0
    torch.manual_seed(seed)
    state = _newest_checkpoint(run_dir)
    if state is not None:
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        draws.bit_generator.state = state['draws']
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        step = state['step']
        print(f'resumed {run_dir.name} at step {step}', flush=True)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.append(1))
    y = torch.zeros(BATCH, dtype=torch.long, device=device)
    B_train = data.pool[:8000]
    t0, last_save = time.perf_counter(), time.perf_counter()

    def run_eval(step, last_loss):
        """Evaluate EMA and raw weights at this step, unless this step's dump already exists."""
        if (run_dir/'evals'/f'step-{step:07d}.npz').exists():
            return
        row, arrays, e0 = dict(step=step, seconds=round(time.perf_counter()-t0, 1), loss=last_loss), {}, time.perf_counter()
        for tag, net in (('ema', ema), ('raw', model)):
            row[tag], arr = s4_evaluate(net, cfg, data, B_train, run_dir/'evals'/f'.partial-{step:07d}'/tag)
            arrays.update({f'{tag}/{k}': v for k, v in arr.items()})
        row['eval_seconds'] = round(time.perf_counter()-e0, 1)
        tmp = run_dir/'evals'/f'.step-{step:07d}.npz.tmp'
        with open(tmp, 'wb') as f:
            np.savez(f, **arrays)
        os.replace(tmp, run_dir/'evals'/f'step-{step:07d}.npz')
        shutil.rmtree(run_dir/'evals'/f'.partial-{step:07d}', ignore_errors=True)
        with open(run_dir/'evals.jsonl', 'a') as f:
            f.write(json.dumps(row)+'\n')
        print('EVAL', run_dir.name, json.dumps({'step': step, 'seconds': row['seconds'], 'eval_seconds': row['eval_seconds'],
              **{t: row[t].get('R1-dev', {}).get('r2', row[t].get('samples', {}).get('valid')) for t in ('ema', 'raw')}}), flush=True)

    if evaluate and step in evals:  # resumed at an eval step whose eval a kill interrupted
        run_eval(step, None)
    while step < steps:
        model.train()
        B = data.pool[draws.integers(len(data.pool), size=BATCH)]
        x = data.x(B).to(device)
        target = torch.tensor((sudoku.solvedness(B)-LOG288)/data.sd_u, dtype=torch.float32, device=device)
        l = loss(model, kind, objective, x, target, y)
        if not torch.isfinite(l):
            raise FloatingPointError(f'NaN/inf loss at step {step+1}')
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        update_ema(ema, model, S4_EMA)
        step += 1
        if stop_at == step:
            stop.append(1)
        if stop or step in evals or time.perf_counter()-last_save > CKPT_SECONDS or step == steps:
            _save_checkpoint(run_dir, step, model, ema, opt, draws)  # before any eval: a kill mid-eval loses no training
            last_save = time.perf_counter()
            if stop:
                print(f'checkpointed at step {step} on signal; exiting for requeue', flush=True)
                return 'stopped'
        if evaluate and step in evals:
            run_eval(step, float(l))
            if stop:
                print(f'signal during eval at step {step}; checkpoint already at this step; exiting for requeue', flush=True)
                return 'stopped'
        if step % 1000 == 0:  # heartbeat: keeps the log alive for the monitor's stall check
            print(f'HB {run_dir.name} step {step} loss {float(l):.4f} t {time.perf_counter()-t0:.0f}s', flush=True)
    (run_dir/'DONE').write_text(json.dumps(dict(step=step)))
    print('DONE', run_dir.name, flush=True)
    return 'done'


def resume_test(device, root):
    """Kill-and-resume equivalence: a run interrupted at step 7 and resumed must end bit-identical to
    an uninterrupted run (model, EMA and optimizer state)."""
    import shutil
    import tempfile
    data = S4Data(root)
    for kind, objective in (('dot', 'eqm_only'), ('direct', 'supervised'), ('fm', 'fm')):
        cfg = dict(kind=kind, objective=objective, size=(2, 64), seed=0)
        tmp = Path(tempfile.mkdtemp())
        train_run(cfg, data, tmp/'a', device, steps=15, evaluate=False)
        assert train_run(cfg, data, tmp/'b', device, steps=15, stop_at=7, evaluate=False) == 'stopped'
        train_run(cfg, data, tmp/'b', device, steps=15, evaluate=False)
        a, b = (_newest_checkpoint(tmp/r) for r in 'ab')
        assert a['step'] == b['step'] == 15
        for part in ('model', 'ema'):
            for k in a[part]:
                assert torch.equal(a[part][k], b[part][k]), (kind, part, k)
        for k, v in a['opt']['state'].items():
            for name in v:
                assert torch.equal(v[name], b['opt']['state'][k][name]), (kind, 'opt', name)
        shutil.rmtree(tmp)
        print(f'PASS resume equivalence: {kind}/{objective} on {device}', flush=True)


def _gpu_settings():
    """Deterministic kernels; TF32 matmuls as upstream train.py (deterministic, faster)."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def s4_bench(data, device):
    """Seconds per training step and peak memory for each §41 arm and size; eval throughput."""
    _gpu_settings()
    rows = []
    y = torch.zeros(BATCH, dtype=torch.long, device=device)
    for size, (depth, width) in S4_SIZES.items():
        for kind, objective in S4_ARMS:
            model = make(kind, depth, width, 0, num_heads=width//64).to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=S4_LR, weight_decay=0)
            torch.cuda.reset_peak_memory_stats()
            draws = np.random.default_rng(0)
            for step in range(130):
                if step == 30:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                B = data.pool[draws.integers(len(data.pool), size=BATCH)]
                target = torch.tensor((sudoku.solvedness(B)-LOG288)/data.sd_u, dtype=torch.float32, device=device)
                l = loss(model, kind, objective, data.x(B).to(device), target, y)
                opt.zero_grad(set_to_none=True)
                l.backward()
                opt.step()
            torch.cuda.synchronize()
            row = dict(size=size, kind=kind, objective=objective, params=sum(q.numel() for q in model.parameters()),
                       s_per_step=(time.perf_counter()-t0)/100, peak_gb=torch.cuda.max_memory_allocated()/1e9)
            t0 = time.perf_counter()
            if kind in ('none', 'fm'):
                keys = data.graphs['s2']['edge_keys'][:100000]
                edge_work(model, kind, keys//80, (keys % 80)//5, keys % 5, data.mu, data.sd)
                row['eval_s_per_1M_edges'] = (time.perf_counter()-t0)*10
            else:
                board_energy(model, sudoku.decode(data.graphs['s2']['needed'][:200000]), data.mu, data.sd)
                row['eval_s_per_1M_boards'] = (time.perf_counter()-t0)*5
            t0 = time.perf_counter()
            sample_boards(model, kind, data.mu, data.sd, 4096, 0)
            row['sample_s_4096'] = time.perf_counter()-t0
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def s4_prepare(out):
    """Build §41 inputs once (deterministic): dev sets (as S3), S2 and S3b pair graphs, a 4M-board pool
    excluding dev orbits and every S2/S3b pair endpoint, standardization on that pool."""
    import landscape
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s2 = sudoku.s2_pairs()
    s2_codes = np.union1d(s2['A'] @ sudoku.P5, s2['B'] @ sudoku.P5)
    s3_train, dev = sudoku.pools(s2_codes)
    s3b = sudoku.fresh_pairs(20261120, np.union1d(s2_codes, s3_train @ sudoku.P5))  # exactly the S3b pairs
    graphs, ends = {}, [s2_codes]
    for g, pr in (('s2', s2), ('s3b', s3b)):
        P = landscape.Pairs(pr['A'], pr['B'], pr['split'], pr['anchor_id'])
        graphs[f'{g}/needed'], graphs[f'{g}/edge_keys'] = P.needed, P.edge_keys
        ends.append(np.union1d(pr['A'] @ sudoku.P5, pr['B'] @ sudoku.P5))
        print(g, len(P.needed), 'boards', len(P.edge_keys), 'edges', flush=True)
    np.savez(out/'s4-graphs.npz', **graphs)
    pool = sudoku.big_pool(4_000_000, 41001, dev, np.unique(np.concatenate(ends)))
    m1 = m2 = np.zeros((1, 5, 1, 1))  # per-channel moments, streamed
    for i in range(0, len(pool), 200000):
        oh = sudoku.onehot(pool[i:i+200000])
        m1 = m1+oh.sum((0, 2, 3), keepdims=True)
        m2 = m2+(oh**2).sum((0, 2, 3), keepdims=True)
    n = len(pool)*16
    mu = m1/n
    sd = np.sqrt(m2/n-mu**2)
    u = np.concatenate([sudoku.solvedness(pool[i:i+200000]) for i in range(0, len(pool), 200000)])
    np.savez(out/'s4-data.npz', pool=pool, mu=mu, sd=sd, sd_u=u.std(), **{f'dev/{k}': v for k, v in dev.items()})
    print('pool', pool.shape, 'distinct', len(np.unique(pool @ sudoku.P5)), 'sd_u', u.std(), flush=True)

if __name__ == '__main__':
    if '--bench' in sys.argv:
        benchmark()
    elif '--smoke' in sys.argv:  # every evaluation path, tiny; writes nothing
        data = Data()
        jobs = [dict(kind=k, objective=o, depth=1, width=64, n_train=500, seed=0, steps=20, lr=1e-4, ema_decay=0.999, evals=(10, 20))
                for k, o in (('direct', 'combined'), ('l2', 'supervised'), ('none', 'conditional'), ('fm', 'fm'), ('mlp', 'supervised'),
                             ('dot', 'eqm_only'), ('none', 'eqm_only'))]
        jobs += [dict(kind='direct', objective='supervised', depth=2, width=64, n_train=500, seed=sd, steps=20, lr=1e-4,
                      ema_decay=0.999, evals=(10, 20)) for sd in (0, 1)]
        out = Path(os.environ['S3_FIT_DIR']) if 'S3_FIT_DIR' in os.environ else None  # scratch outputs for landscape_test --smoke
        for r in run_jobs(data, jobs, out and out/'fit-results.json', out and out/'fit-states.pt', processes=5):
            print(name_of(r), json.dumps({t: r['evals'][-1][t].get('R1-dev', {}).get('r2') for t in ('ema', 'raw')}))
    elif '--run' in sys.argv:  # Phase 3 grid, spec §40
        results, states = HERE/'fit-results.json', HERE/'fit-states.pt'
        assert not results.exists() and not states.exists(), 'refusing to overwrite'
        check = json.loads((HERE/'fit-lrcheck.json').read_text())
        final = {r['lr']: r['evals'][-1]['ema']['R1-dev']['r2'] for r in check}
        lr = 3e-4 if final[3e-4] > final[1e-4] else 1e-4  # ties go to the canonical 1e-4
        print('LR', lr, json.dumps(final), flush=True)
        base = dict(steps=8000, lr=lr, ema_decay=0.999, evals=(1000, 2500, 5000, 8000))
        jobs = [dict(kind=k, objective=o, depth=2, width=128, n_train=n, seed=0, **base)
                for o in ('combined', 'supervised') for k in ('dot', 'l2', 'direct') for n in (64000, 16000)]
        jobs += [dict(kind=k, objective=o, depth=2, width=128, n_train=64000, seed=0, **base)
                 for k, o in (('dot', 'eqm_only'), ('l2', 'eqm_only'), ('direct', 'eqm_only'), ('none', 'eqm_only'),
                              ('none', 'conditional'), ('fm', 'fm'))]
        jobs += [dict(kind='direct', objective='supervised', depth=4, width=128, n_train=64000, seed=sd, **base) for sd in (0, 1)]
        jobs += [dict(kind='mlp', objective='supervised', depth=0, width=512, n_train=n, seed=0, **base) for n in (64000, 16000)]
        # The MLP's own S2 recipe too (lr 1e-3, 10k steps): the gate uses the stronger MLP (§40).
        jobs += [dict(kind='mlp', objective='supervised', depth=0, width=512, n_train=n, seed=0, steps=10000, lr=1e-3,
                      ema_decay=0.999, evals=(1000, 2500, 5000, 10000)) for n in (64000, 16000)]
        assert len(jobs) == 24
        run_jobs(Data(), jobs, results, states, processes=3)  # 3 workers: 7 contend for memory bandwidth (§40)
    elif '--s4-prepare' in sys.argv:  # §41: python fit.py --s4-prepare OUTDIR
        s4_prepare(sys.argv[sys.argv.index('--s4-prepare')+1])
    elif '--s4-resume-test' in sys.argv:  # python fit.py --s4-resume-test DATADIR [cuda]
        i = sys.argv.index('--s4-resume-test')
        resume_test('cuda' if 'cuda' in sys.argv else 'cpu', sys.argv[i+1])
    elif '--s4-run' in sys.argv:  # python fit.py --s4-run INDEX DATADIR RUNSDIR  (one array task)
        i = sys.argv.index('--s4-run')
        cfg = S4_GRID[int(sys.argv[i+1])]
        train_run(cfg, S4Data(sys.argv[i+2]), Path(sys.argv[i+3])/s4_name(cfg), 'cuda')
    elif '--s4-bench' in sys.argv:  # python fit.py --s4-bench DATADIR
        s4_bench(S4Data(sys.argv[sys.argv.index('--s4-bench')+1]), 'cuda')
    elif '--s4-smoke' in sys.argv:  # python fit.py --s4-smoke INDEX DATADIR RUNSDIR: 300 steps, evals at 150 and 300
        i = sys.argv.index('--s4-smoke')
        cfg = S4_GRID[int(sys.argv[i+1])]
        train_run(cfg, S4Data(sys.argv[i+2]), Path(sys.argv[i+3])/(s4_name(cfg)+'-smoke'), 'cuda', steps=300, evals=(150, 300))
    elif '--samples' in sys.argv:  # §41 Phase A: generative-quality baseline of the S3 label-free fits
        out = HERE/'samples-baseline.json'
        assert not out.exists(), 'refusing to overwrite'
        torch.set_num_threads(8)
        states = torch.load(HERE/'fit-states.pt', weights_only=False)
        std = states.pop('_standardization')
        train_codes = np.unique(Data().full_train @ sudoku.P5)
        premise = json.loads((HERE/'landscape-results.json').read_text())['energies']
        rows = {}
        for name, st in states.items():
            kind, objective = name.split('/')[:2]
            if objective not in ('eqm_only', 'fm'):
                continue
            model = make(kind, 2, 128, 0)
            model.load_state_dict(st['raw'])
            for tag in ('raw', 'ema'):
                model.load_state_dict(st[tag])
                rows[f'{name}/{tag}'] = dict(sample_quality(sample_boards(model, kind, std['mu'], std['sd'], 4096, 0), train_codes),
                                             within_k_density_rho=premise[name]['premise']['within_k'])
                print(f'{name}/{tag}', json.dumps({k: v for k, v in rows[f"{name}/{tag}"].items() if k != 'k_hist'}), flush=True)
        reference = sudoku.sample(np.random.default_rng(7), 4096, range(4, 11))  # the sampler itself: valid = 1, TV ≈ 0
        rows['reference/sampler'] = sample_quality(reference, train_codes)
        out.write_text(json.dumps(rows, indent=1))
    elif '--lr-check' in sys.argv:  # Phase 2: lr locked on dev R² only (one configuration)
        out = HERE/'fit-lrcheck.json'
        assert not out.exists(), 'refusing to overwrite'
        data = Data()
        jobs = [dict(kind='direct', objective='supervised', depth=2, width=128, n_train=64000, seed=0, steps=2000, lr=lr,
                     ema_decay=0.999, evals=(500, 1000, 1500, 2000)) for lr in (1e-4, 3e-4)]
        records = run_jobs(data, jobs, None, None, processes=2)
        out.write_text(json.dumps(records, indent=1))
