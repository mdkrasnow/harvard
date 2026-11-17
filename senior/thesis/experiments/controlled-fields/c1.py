"""Frozen C1 field experiment. CPU only; no protein data or label access.

Run from any directory. Refuses to overwrite completed evidence. Native scalar
forward/head/initialization are reused; vector/dot heads are disclosed controls.
"""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'models'))
from scalar_eqm import ProteinScalarEqM, CANONICAL_COMMIT, _models

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST = HERE / 'c1-results.npz'
assert not DEST.exists(), 'Refusing to overwrite completed C1 evidence.'
SPEC = HERE.parents[1] / 'documentation/Informed Thesis Plan/experimental-specification.md'
SOURCE = Path(__file__).read_bytes()
N_STEPS, BATCH = 5000, 256
KINDS = ('scalar', 'vector', 'dot')
store, fits, rows = {}, {}, []


def potential(x):
    a, b = x.unbind(1)
    return .25*(a*a-1)**2 + .5*(b-.5*a)**2 + .1*a


def true_field(x):
    a, b = x.unbind(1)
    return torch.stack((-a*(a*a-1)+.5*(b-.5*a)-.1, -b+.5*a), 1)


class Control(nn.Module):
    def __init__(self, reference, kind):
        super().__init__()
        self.core, self.kind = copy.deepcopy(reference), kind
        if kind != 'scalar':
            self.core.energy_head.linear = nn.Linear(64, 2)
            nn.init.zeros_(self.core.energy_head.linear.weight)
            nn.init.zeros_(self.core.energy_head.linear.bias)

    def raw(self, x):
        c = self.core
        t = x.new_zeros(len(x))
        y = torch.zeros(len(x), dtype=torch.long)
        h = c.x_embedder(x) + c.pos_embed
        condition = c.t_embedder(t) + c.y_embedder(y, self.training)
        head = c.energy_head
        shift, scale = head.adaLN_modulation(condition).chunk(2, 1)
        return head.linear(_models.modulate(head.norm_final(h), shift, scale)).squeeze(1)

    def energy(self, x):
        if self.kind == 'scalar':
            return self.core.energy(x)
        assert self.kind == 'dot'
        return -(x*self.raw(x)).sum(1)

    def field(self, x, train=False):
        if self.kind == 'scalar':
            return self.core(x, train=train)
        with torch.enable_grad():
            if self.kind == 'vector':
                return self.raw(x)
            x.requires_grad_(True)
            return -torch.autograd.grad(self.energy(x).sum(), x, create_graph=train)[0]


def batches_field(model, points):
    out = []
    for x in points.split(2048):
        out.append(model.field(x.detach().clone()).detach())
    return torch.cat(out)


def metrics(model, points):
    f = batches_field(model, points)
    target = true_field(points)
    result = {'field_nmse': float((f-target).square().sum()/target.square().sum())}
    if model.kind != 'vector':
        with torch.no_grad():
            energies = torch.cat([model.energy(x) for x in points.split(2048)])
            energies -= model.energy(torch.zeros(1, 2))[0]
        w = potential(points)-potential(torch.zeros(1, 2))[0]
        result['energy_nrmse'] = float((energies-w).square().mean().sqrt()/potential(points).std(correction=0))
    return result


validation = torch.tensor(np.random.default_rng(20261021).uniform(-2, 2, (4096, 2)), dtype=torch.float32)
store['validation/points'] = validation.numpy()
shared_hashes = {}
for seed in range(3):
    torch.manual_seed(seed)
    ref = ProteinScalarEqM(2, 64)
    models = {kind: Control(ref, kind) for kind in KINDS}
    for key, tensor in ref.state_dict().items():
        if key.startswith('energy_head.linear.'):
            continue
        assert all(torch.equal(model.core.state_dict()[key], tensor) for model in models.values()), key
    for model in models.values():
        assert torch.count_nonzero(model.field(torch.ones(5, 2))) == 0
    shared_hashes[str(seed)] = hashlib.sha256(b''.join(v.numpy().tobytes() for k, v in ref.state_dict().items()
                                                     if not k.startswith('energy_head.linear.'))).hexdigest()
    fits[seed] = {'initial': models}

# Nonzero-output parity preflight exercises the reused scalar forward and controls.
for kind, initial in fits[0]['initial'].items():
    model = copy.deepcopy(initial)
    with torch.no_grad():
        model.core.energy_head.linear.weight.fill_(.03)
    x = torch.tensor([[.3, -.4], [-.7, .6]])
    f = model.field(x.clone(), train=True)
    assert torch.isfinite(f).all()
    loss = (f-true_field(x)).square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())
    if kind != 'vector':
        h = 1e-3
        fd = torch.stack([-(model.energy(x+torch.eye(2)[j]*h)-model.energy(x-torch.eye(2)[j]*h))/(2*h)
                          for j in range(2)], 1)
        torch.testing.assert_close(f.detach(), fd, atol=2e-4, rtol=.01)
    else:
        torch.testing.assert_close(f, model.raw(x))


def train_group(rate):
    for seed in range(3):
        for kind in KINDS:
            model = copy.deepcopy(fits[seed]['initial'][kind])
            optimizer = torch.optim.Adam(model.parameters(), lr=rate)
            rng, draw_hash = np.random.default_rng(seed), hashlib.sha256()
            trace, snapshots, finite = [], [], True
            begin = time.perf_counter()
            for step in range(1, N_STEPS+1):
                array = rng.uniform(-2, 2, (BATCH, 2)).astype('float32')
                draw_hash.update(array.tobytes())
                x = torch.from_numpy(array)
                optimizer.zero_grad(set_to_none=True)
                field = model.field(x, train=True)
                loss = (field-true_field(x).detach()).square().mean()
                if not torch.isfinite(loss):
                    finite = False
                    break
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    finite = False
                    break
                optimizer.step()
                if step % 250 == 0:
                    elapsed = time.perf_counter()-begin
                    trace.append([step, elapsed, float(loss.detach())])
                    snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            seconds = time.perf_counter()-begin
            validation_metrics = metrics(model, validation) if finite else {'field_nmse': float('inf')}
            label = f'lr{rate:g}/seed{seed}/{kind}'
            fits[seed][rate, kind] = (model, snapshots, trace)
            row = dict(label=label, seed=seed, kind=kind, lr=rate, finite=finite,
                       seconds=seconds, max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                       parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       draw_sha256=draw_hash.hexdigest(), validation=validation_metrics)
            rows.append(row)
            print(json.dumps(row), flush=True)
            store[label+'/trace'] = np.array(trace)
            for key, value in model.state_dict().items():
                store[label+'/state/'+key] = value.detach().numpy()
        assert len({r['draw_sha256'] for r in rows if r['seed'] == seed and r['lr'] == rate}) == 1


train_group(.001)
rescue = any(not r['finite'] or (r['kind'] == 'scalar' and
             (r['validation']['field_nmse'] > .05 or r['validation'].get('energy_nrmse', float('inf')) > .10))
             for r in rows)
if rescue:
    print('Validation triggered the predeclared matched rescue; no test evaluation has occurred.', flush=True)
    train_group(.0001)

# All allowed fits are locked here; no subsequent metric can trigger fitting.
locked = hashlib.sha256(b''.join(v.tobytes() for k, v in sorted(store.items()) if '/state/' in k)).hexdigest()
points = torch.tensor(np.random.default_rng(20261022).uniform(-2, 2, (32768, 2)), dtype=torch.float32)
starts = torch.tensor(np.random.default_rng(20261023).uniform(-2, 2, (1024, 2)), dtype=torch.float32)
store['test/points'], store['basins/starts'] = points.numpy(), starts.numpy()
roots = np.sort(np.roots([1, 0, -1, .1]))
critical = torch.tensor(np.c_[roots, .5*roots], dtype=torch.float32)
minima = critical[[0, 2]]
barriers = potential(critical[1:2])-potential(minima)


def descent(field):
    x, valid, paths = starts.clone(), torch.ones(len(starts), dtype=torch.bool), []
    for step in range(1000):
        if step % 50 == 0:
            paths.append(x[:32].numpy().copy())
        # Invalid trajectories remain explicitly failed; zero is only a safe evaluation input.
        safe = torch.where(valid[:, None], x, torch.zeros_like(x))
        x = (safe+.01*field(safe)).detach()
        valid &= torch.isfinite(x).all(1) & (x.abs() <= 2).all(1)
    paths.append(x[:32].numpy().copy())
    distances = torch.cdist(x, minima)
    return x, valid, distances.argmin(1), distances.min(1).values, np.array(paths)


oracle_end, oracle_valid, oracle_basin, oracle_distance, oracle_paths = descent(true_field)
assert oracle_valid.all() and (oracle_distance < .1).float().mean() >= .99
store['basins/oracle_end'], store['basins/oracle_paths'] = oracle_end.numpy(), oracle_paths


def loop_integral(model):
    corners = torch.tensor([[-1.5,-1.5],[1.5,-1.5],[1.5,1.5],[-1.5,1.5],[-1.5,-1.5]])
    integrals = []
    for a, b in zip(corners[:-1], corners[1:]):
        t = (torch.arange(512)+.5)/512
        x = a+(b-a)*t[:, None]
        integrals.append((batches_field(model, x)*(b-a)).sum().item()/512)
    return sum(integrals)


def vector_path(model, a, b, elbow=False):
    points = [a, torch.stack((b[0], a[1])), b] if elbow else [a, b]
    total = 0.
    for p, q in zip(points[:-1], points[1:]):
        t = (torch.arange(512)+.5)/512
        total -= float((batches_field(model, p+(q-p)*t[:, None])*(q-p)).sum()/512)
    return total


for row in rows:
    seed, rate, kind, label = row['seed'], row['lr'], row['kind'], row['label']
    model, snapshots, trace = fits[seed][rate, kind]
    if not row['finite']:
        row['test'] = {'failed': True}
        continue
    row['test'] = metrics(model, points)
    f = batches_field(model, points)
    store[label+'/test_field'] = f.numpy()
    with torch.enable_grad():
        x = validation[:1024].clone().requires_grad_()
        field = model.field(x, train=True)
        dx = torch.autograd.grad(field[:, 0].sum(), x, retain_graph=True)[0]
        dy = torch.autograd.grad(field[:, 1].sum(), x)[0]
        row['test']['curl_rms'] = float((dy[:, 0]-dx[:, 1]).square().mean().sqrt())
    row['test']['loop_integral'] = loop_integral(model)
    if kind != 'vector':
        with torch.no_grad():
            learned = model.energy(critical[1:2])-model.energy(minima)
        row['test']['barrier_absolute_errors'] = (learned-barriers).abs().tolist()
    else:
        row['test']['barriers_straight'] = [vector_path(model, a, critical[1]) for a in minima]
        row['test']['barriers_elbow'] = [vector_path(model, a, critical[1], True) for a in minima]
    end, valid, basin, distance, paths = descent(lambda x: model.field(x).detach())
    row['test']['basin_agreement'] = float((valid & oracle_valid & (basin == oracle_basin) & (distance < .1)).float().mean())
    row['test']['trajectory_failure_fraction'] = float((~valid).float().mean())
    store[label+'/endpoints'], store[label+'/paths'] = end.numpy(), paths
    store[label+'/valid'] = valid.numpy()
    # Equal-wall-time comparison uses only checkpoints at/below the common measured training budget.
    budget = min(r['seconds'] for r in rows if r['seed'] == seed and r['lr'] == rate)
    eligible = [i for i, t in enumerate(trace) if t[1] <= budget]
    if eligible:
        i = eligible[-1]
        timed = copy.deepcopy(model)
        timed.load_state_dict(snapshots[i])
        row['equal_wall_time'] = dict(budget_seconds=budget, checkpoint_step=trace[i][0],
                                      checkpoint_seconds=trace[i][1], **metrics(timed, points))
    row['pass'] = (row['test']['field_nmse'] <= .05 and row['test'].get('energy_nrmse', 0) <= .10
                   and row['test']['basin_agreement'] >= .95)
    print('TEST '+json.dumps(row), flush=True)

scalar_rows = [r for r in rows if r['kind'] == 'scalar']
# Rescue is reported independently; a failed primary test is not erased.
passes = {f'{rate:g}': all(r.get('pass', False) for r in scalar_rows if r['lr'] == rate)
          for rate in sorted({r['lr'] for r in rows})}
passed = passes.get('0.001', False) or (rescue and passes.get('0.0001', False))
metadata = dict(stage='C1', canonical_commit=CANONICAL_COMMIT, source_sha256=hashlib.sha256(SOURCE).hexdigest(),
                specification_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),
                locked_state_sha256=locked, shared_initial_hashes=shared_hashes,
                seeds=[0,1,2], steps=N_STEPS, batch=BATCH, dtype='float32', device='cpu', threads=4,
                torch=torch.__version__, numpy=np.__version__, rescue_triggered=rescue,
                direct_scalar_gate_by_rate=passes, proceed_c2=bool(passed), rows=rows,
                oracle_barriers=barriers.tolist(),
                limitation='Fixed-width control readouts have slightly different counts; equal-time metrics use the last available checkpoint below the budget; process RSS is cumulative, not per-fit allocation.')
# One archive contains numeric evidence, final states, source and rendered figure.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
axis = torch.linspace(-2, 2, 81)
yy, xx = torch.meshgrid(axis, axis, indexing='ij')
grid = torch.stack((xx.flatten(), yy.flatten()), 1)
fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
axes[0,0].contourf(xx, yy, potential(grid).reshape(81,81), levels=25)
axes[0,0].set_title('True potential W')
axes[1,0].plot(oracle_paths[:,:,0], oracle_paths[:,:,1], alpha=.4)
axes[1,0].set_title('Exact-field paths (first 32)')
for j, kind in enumerate(KINDS, 1):
    model = fits[0][.0001 if rescue else .001, kind][0]
    errors = (batches_field(model, grid)-true_field(grid)).square().sum(1).sqrt().reshape(81,81)
    image = axes[0,j].imshow(errors, extent=(-2,2,-2,2), origin='lower')
    fig.colorbar(image, ax=axes[0,j], label='Field error norm')
    axes[0,j].set_title(kind+' seed 0 (fixed display)')
    paths = store[f'lr{.0001 if rescue else .001:g}/seed0/{kind}/paths']
    axes[1,j].plot(paths[:,:,0], paths[:,:,1], alpha=.4)
    axes[1,j].set_title('Common-start paths')
for ax in axes.flat:
    ax.set(xlim=(-2,2), ylim=(-2,2), xlabel='x', ylabel='y')
buffer = io.BytesIO(); fig.savefig(buffer, format='png', dpi=130); plt.close(fig)
store['figure/png'] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
store['metadata/json'] = np.array(json.dumps(metadata, allow_nan=False))
store['source/python'] = np.frombuffer(SOURCE, dtype=np.uint8)
store['specification/markdown'] = np.array(SPEC.read_text())
# Exclusive creation prevents a second invocation from overwriting evidence.
with DEST.open('xb') as output:
    np.savez_compressed(output, **store)
print('COMPLETE '+json.dumps(dict(archive=str(DEST), sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
                                  proceed_c2=bool(passed), scalar_gate_by_rate=passes)), flush=True)
