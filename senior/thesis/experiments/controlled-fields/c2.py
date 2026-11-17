"""C2 native hidden-gamma EqM; exact mixture Bayes oracle and grid projection.

Requires a passing, immutable C1 archive. Reuses its exact Control declaration
and the pinned native scalar/transport. Never reads a protein assay.
"""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM, eqm_loss, _models, CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST = HERE/'c2-results.npz'
assert not DEST.exists(), 'Refusing to overwrite C2 evidence.'
SOURCE = Path(__file__).read_bytes()
SPEC = HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md'
with np.load(HERE/'c1-results.npz', allow_pickle=False) as archive:
    c1 = json.loads(str(archive['metadata/json']))
    assert c1['proceed_c2'], 'C1 gate failed; C2 is blocked.'
    c1_source = archive['source/python'].tobytes()
assert hashlib.sha256(c1_source).hexdigest() == c1['source_sha256']
node = next(n for n in ast.parse(c1_source).body if isinstance(n, ast.ClassDef) and n.name == 'Control')
exec(compile(ast.Module(body=[node], type_ignores=[]), 'archived_C1_Control', 'exec'))

MEANS = np.array([[-1.5,-.5],[1.5,-.5],[0,1.5]])
WEIGHTS = np.array([.6,.3,.1])
COV = []
for angle in [0, np.pi/4, -np.pi/6]:
    r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    COV.append(r@np.diag([.04,.16])@r.T)
COV = np.array(COV)
CHOLESKY = np.linalg.cholesky(COV)
KINDS, STEPS, BATCH = ('scalar','vector','dot'), 5000, 256
store, rows, fits = {}, [], {}


class Oracle:
    def __init__(self, order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        terms = []
        for lo, hi in [(0.,.8),(.8,1.)]:
            for node, weight in zip(nodes, weights):
                g, w = (lo+hi)/2+(hi-lo)*node/2, weight*(hi-lo)/2
                c = 4*min(1.,5-5*g)
                for mu, cov, pi in zip(MEANS, COV, WEIGHTS):
                    v = g*g*cov+(1-g)**2*np.eye(2)
                    inv = np.linalg.inv(v)
                    b = g*cov-(1-g)*np.eye(2)
                    conditional = cov+np.eye(2)-b@inv@b
                    terms.append((g*mu, inv, w*pi/(2*np.pi*np.sqrt(np.linalg.det(v))),
                                  c*mu, c*b@inv, c*c*np.trace(conditional)))
        self.mean, self.inv, self.mass, self.offset, self.linear, self.variance = map(np.array, zip(*terms))
        self.order = order

    def __call__(self, points, moments=False):
        points = np.asarray(points, dtype=float)
        output = []
        for chunk in np.array_split(points, max(1, int(np.ceil(len(points)/1024)))):
            delta = chunk[None,:,:]-self.mean[:,None,:]
            p = self.mass[:,None]*np.exp(-.5*np.einsum('tbi,tij,tbj->tb', delta, self.inv, delta))
            target = self.offset[:,None,:]+np.einsum('tij,tbj->tbi', self.linear, delta)
            density = p.sum(0)
            assert (density > 0).all()
            field = (p[:,:,None]*target).sum(0)/density[:,None]
            second = (p*((target*target).sum(2)+self.variance[:,None])).sum(0)/density/2
            output.append((density,field,second))
        density, field, second = (np.concatenate([o[j] for o in output]) for j in range(3))
        if moments:
            assert (second-(field*field).mean(1)).min() > -1e-8
            return density, field, second
        return field


def draws(rng, count):
    clean, gamma, noise = [], [], []
    total, rejected = 0, 0
    while sum(len(x) for x in clean) < count:
        n = count-sum(len(x) for x in clean)
        k = rng.choice(3, size=n, p=WEIGHTS)
        z = MEANS[k]+np.einsum('bij,bj->bi', CHOLESKY[k], rng.standard_normal((n,2)))
        g, e = rng.uniform(0,1,(n,1)), rng.standard_normal((n,2))
        u = g*z+(1-g)*e
        mask = (np.abs(u) <= 4).all(1)
        total += n; rejected += int((~mask).sum())
        clean.append(z[mask]); gamma.append(g[mask]); noise.append(e[mask])
    return tuple(np.concatenate(v).astype('float32') for v in (clean,gamma,noise)), total, rejected


def projection(size, oracle):
    axis = np.linspace(-4,4,size)
    xx, yy = np.meshgrid(axis,axis)
    points = np.c_[xx.ravel(), yy.ravel()]
    ids = np.arange(size*size).reshape(size,size)
    left = np.r_[ids[:,:-1].ravel(), ids[:-1,:].ravel()]
    right = np.r_[ids[:,1:].ravel(), ids[1:,:].ravel()]
    dim = np.r_[np.zeros(size*(size-1),int),np.ones(size*(size-1),int)]
    middle = (points[left]+points[right])/2
    density, field, second = oracle(middle, True)
    spacing = axis[1]-axis[0]
    mass = density*spacing**2
    boundary = ((dim == 0)&np.isclose(abs(middle[:,1]),4))|((dim == 1)&np.isclose(abs(middle[:,0]),4))
    mass[boundary] *= .5
    root, row = np.sqrt(mass), np.arange(len(left))
    a = coo_matrix((np.r_[-root/spacing,root/spacing],(np.r_[row,row],np.r_[left,right])),
                   shape=(len(left),len(points))).tocsr()
    b = -root*field[row,dim]
    gauge = len(points)//2
    reduced = a[:,np.arange(len(points)) != gauge]
    energy = spsolve(reduced.T@reduced,reduced.T@b)
    residual = reduced@energy-b
    normal_error = float(np.linalg.norm(reduced.T@residual)/np.linalg.norm(reduced.T@b))
    assert normal_error < 1e-8
    full = np.insert(energy,gauge,0)
    ratio = float(residual@residual/(b@b))
    store[f'projection{size}/energy'] = full.reshape(size,size)
    store[f'projection{size}/edge_field'] = field
    store[f'projection{size}/edge_density'] = density
    return dict(size=size, residual_over_oracle_energy=ratio, normal_error=normal_error)


# No learning or final-test scoring occurs while the oracle comparator is checked.
val_draws, _, _ = draws(np.random.default_rng(20261021),4096)
vz, vg, ve = val_draws
vu = vg*vz+(1-vg)*ve
validation = torch.from_numpy(vu)
grid_axis = np.linspace(-4,4,65)
grid = np.stack(np.meshgrid(grid_axis,grid_axis),axis=-1).reshape(-1,2)
order, oracle = 32, Oracle(32)
refinements = []
while True:
    old = oracle(grid)
    refined = Oracle(order*2)
    new = refined(grid)
    change = float(np.linalg.norm(new-old)/np.linalg.norm(new))
    refinements.append([order*2,change])
    oracle, order = refined, order*2
    if change < 1e-5:
        break
    assert order < 512, 'Oracle refinement failed; stop before training.'
projections = [projection(n,oracle) for n in [65,129]]
projection_ratio = projections[-1]['residual_over_oracle_energy']
assert abs(projections[0]['residual_over_oracle_energy']-projection_ratio) < .005
vden, vfield, vsecond = oracle(vu,True)
store.update({'validation/u':vu,'validation/gamma':vg,'validation/oracle_field':vfield})
print('ORACLE '+json.dumps(dict(order=order, refinements=refinements, projections=projections)),flush=True)


class NativeModel(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, x, t=None, train=False, **kwargs):
        return self.model.field(x.flatten(1), train=train)[:,:,None,None]


# Exact native transport versus explicitly written fixed-input loss and gradients.
torch.manual_seed(20261021)
preflight = Control(ProteinScalarEqM(2,64),'scalar')
with torch.no_grad():
    preflight.core.energy_head.linear.weight.normal_(0,.02)
z,g,e = (torch.from_numpy(x[:8]) for x in val_draws)
native = eqm_loss(NativeModel(preflight),z,g,e)
u = g*z+(1-g)*e
target = (4*torch.minimum(torch.ones_like(g),5-5*g))*(z-e)
manual = (preflight.field(u.clone(),train=True)-target).square().mean()
params = [p for p in preflight.parameters() if p.requires_grad]
grad1 = torch.autograd.grad(native,params,allow_unused=True)
grad2 = torch.autograd.grad(manual,params,allow_unused=True)
torch.testing.assert_close(native,manual,atol=1e-6,rtol=1e-6)
for a,b in zip(grad1,grad2):
    assert (a is None) == (b is None)
    if a is not None: torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
print('PASS: raw native fixed-draw loss and all parameter gradients match.',flush=True)


def field_batches(model, points):
    return torch.cat([model.field(x.clone()).detach() for x in points.split(2048)])


def risk(model, points, target):
    predictions = field_batches(model, points).numpy()
    relative = float(np.sum((predictions-target)**2)/np.sum(target**2))
    return dict(relative_bayes_excess=relative,
                additional_above_projection=relative-projection_ratio), predictions


for seed in range(3):
    torch.manual_seed(seed)
    reference = ProteinScalarEqM(2,64)
    fits[seed] = {'initial':{k:Control(reference,k) for k in KINDS}}
    for name,tensor in reference.state_dict().items():
        if not name.startswith('energy_head.linear.'):
            assert all(torch.equal(m.core.state_dict()[name],tensor) for m in fits[seed]['initial'].values())


def train_group(rate):
    for seed in range(3):
        for kind in KINDS:
            model = copy.deepcopy(fits[seed]['initial'][kind])
            wrapped = NativeModel(model)
            opt = torch.optim.Adam(model.parameters(),lr=rate)
            rng, digest = np.random.default_rng(seed), hashlib.sha256()
            trace, total, rejected, finite = [],0,0,True
            begin = time.perf_counter()
            for step in range(1,STEPS+1):
                arrays, n, r = draws(rng,BATCH)
                total += n; rejected += r
                for a in arrays: digest.update(a.tobytes())
                z,g,e = map(torch.from_numpy,arrays)
                opt.zero_grad(set_to_none=True)
                loss = eqm_loss(wrapped,z,g,e)
                if not torch.isfinite(loss): finite=False; break
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    finite=False; break
                opt.step()
                if step%250 == 0: trace.append([step,time.perf_counter()-begin,float(loss.detach())])
            seconds = time.perf_counter()-begin
            vmetrics = risk(model,validation,vfield)[0] if finite else {'failed':True}
            label = f'lr{rate:g}/seed{seed}/{kind}'
            fits[seed][rate,kind] = model
            row = dict(label=label,seed=seed,kind=kind,lr=rate,finite=finite,seconds=seconds,
                       parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                       draw_sha256=digest.hexdigest(),rejection_fraction=rejected/total,validation=vmetrics)
            rows.append(row)
            store[label+'/trace'] = np.array(trace)
            for name,tensor in model.state_dict().items(): store[label+'/state/'+name] = tensor.detach().numpy()
            print('FIT '+json.dumps(row),flush=True)
        assert len({r['draw_sha256'] for r in rows if r['seed']==seed and r['lr']==rate}) == 1


train_group(.001)
# The rescue is available only on validation/nonfinite failure, before test scoring.
rescue = any(not r['finite'] for r in rows) or any(
    next(r for r in rows if r['seed']==seed and r['kind']=='scalar')['validation']['additional_above_projection'] > .05
    and next(r for r in rows if r['seed']==seed and r['kind']=='vector')['validation']['relative_bayes_excess'] <= .05
    for seed in range(3))
if rescue:
    print('Predeclared validation rescue triggered.',flush=True)
    train_group(.0001)
locked = hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/state/' in k)).hexdigest()
# Test draws are first created after locking all permitted fits.
test_draws,total,rejected = draws(np.random.default_rng(20261022),32768)
z,g,e = test_draws
u = g*z+(1-g)*e
_, test_field, second = oracle(u,True)
test_u = torch.from_numpy(u)
field_energy = float(np.mean(test_field**2))
noise = float(np.mean(second-np.mean(test_field**2,axis=1)))
store.update({'test/u':u,'test/gamma':g,'test/oracle_field':test_field,'test/conditional_second':second})

rng = np.random.default_rng(20261023)
starts = []
while sum(len(x) for x in starts) < 1024:
    x = rng.standard_normal((1024-sum(len(x) for x in starts),2))
    starts.append(x[(abs(x)<=4).all(1)])
starts = np.concatenate(starts).astype('float32')
store['sampler/starts'] = starts


def sample(field):
    x, valid, paths = starts.copy(), np.ones(len(starts),bool), []
    for step in range(1000):
        if step%50 == 0: paths.append(x[:32].copy())
        safe = np.where(valid[:,None],x,0)
        x = safe+.01*field(safe)
        valid &= np.isfinite(x).all(1)&(abs(x)<=4).all(1)
    paths.append(x[:32].copy())
    return x,valid,np.array(paths)


oracle_end,oracle_valid,oracle_paths = sample(oracle)
store['sampler/oracle_end'],store['sampler/oracle_valid'],store['sampler/oracle_paths'] = oracle_end,oracle_valid,oracle_paths
rng = np.random.default_rng(20261024)
directions = rng.standard_normal((128,2)); directions /= np.linalg.norm(directions,axis=1)[:,None]
k = rng.choice(3,1024,p=WEIGHTS)
reference_samples = MEANS[k]+np.einsum('bij,bj->bi',CHOLESKY[k],rng.standard_normal((1024,2)))
store['sampler/reference_samples'],store['sampler/directions'] = reference_samples,directions


def distribution(x,valid):
    if not valid.any(): return {'valid_fraction':0.,'sw1':None,'component_frequencies':None}
    from scipy.stats import wasserstein_distance
    clean = x[valid]
    sw = float(np.mean([wasserstein_distance(clean@direction,reference_samples@direction) for direction in directions]))
    logs=[]
    for mu,cov,weight in zip(MEANS,COV,WEIGHTS):
        d = clean-mu
        logs.append(np.log(weight)-.5*np.log(np.linalg.det(cov))-.5*np.einsum('bi,ij,bj->b',d,np.linalg.inv(cov),d))
    assigned=np.argmax(logs,axis=0)
    return dict(valid_fraction=float(valid.mean()),sw1=sw,
                component_frequencies=(np.bincount(assigned,minlength=3)/len(assigned)).tolist())


oracle_distribution = distribution(oracle_end,oracle_valid)
print('ORACLE SAMPLER '+json.dumps(oracle_distribution),flush=True)
for row in rows:
    if not row['finite']: row['pass']=False;continue
    model = fits[row['seed']][row['lr'],row['kind']]
    result,field = risk(model,test_u,test_field)
    label=row['label']; store[label+'/test_field']=field
    result['by_gamma']={}
    for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.]):
        mask=(g[:,0]>=lo)&(g[:,0]<hi)
        result['by_gamma'][f'{lo:g}-{hi:g}']=float(np.sum((field[mask]-test_field[mask])**2)/np.sum(test_field[mask]**2))
    end,valid,paths=sample(lambda a:field_batches(model,torch.tensor(a,dtype=torch.float32)).numpy())
    store[label+'/endpoints'],store[label+'/valid'],store[label+'/paths']=end,valid,paths
    result['sampler']=distribution(end,valid)
    common=valid&oracle_valid
    result['sampler']['endpoint_rmse_to_oracle']=float(np.sqrt(np.mean((end[common]-oracle_end[common])**2))) if common.any() else None
    result['sampler']['common_valid_fraction']=float(common.mean())
    # Neural curl (a derivative diagnostic, not a learning target).
    x=validation[:1024].clone().requires_grad_()
    f=model.field(x,train=True)
    dx=torch.autograd.grad(f[:,0].sum(),x,retain_graph=True)[0]
    dy=torch.autograd.grad(f[:,1].sum(),x)[0]
    result['curl_rms']=float((dy[:,0]-dx[:,1]).square().mean().sqrt())
    # Common counterclockwise rectangle, paired midpoint quadrature.
    corners=np.array([[-2.,-2.],[2.,-2.],[2.,2.],[-2.,2.],[-2.,-2.]])
    loop=0.
    for a,b in zip(corners[:-1],corners[1:]):
        q=a+(b-a)*((np.arange(512)+.5)/512)[:,None]
        loop+=float((field_batches(model,torch.tensor(q,dtype=torch.float32)).numpy()*(b-a)).sum()/512)
    result['loop_integral']=loop
    error=result['relative_bayes_excess'] if row['kind']=='vector' else result['additional_above_projection']
    row['test']=result
    row['pass']=bool(error<=.05 and valid.mean()>=oracle_valid.mean()-.05)
    print('TEST '+json.dumps(row),flush=True)

passes={f'{rate:g}':all(r.get('pass',False) for r in rows if r['lr']==rate) for rate in sorted({r['lr'] for r in rows})}
passed=passes.get('0.001',False) or (rescue and passes.get('0.0001',False))
metadata=dict(stage='C2',canonical_commit=CANONICAL_COMMIT,source_sha256=hashlib.sha256(SOURCE).hexdigest(),
              specification_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),c1_archive_sha256=hashlib.sha256((HERE/'c1-results.npz').read_bytes()).hexdigest(),
              locked_state_sha256=locked,seeds=[0,1,2],steps=STEPS,batch=BATCH,threads=4,device='cpu',dtype='float32',
              oracle_order=order,oracle_refinements=refinements,projections=projections,
              test_oracle_field_energy=field_energy,test_irreducible_noise=noise,test_rejection_fraction=rejected/total,
              oracle_distribution=oracle_distribution,rescue_triggered=rescue,gate_by_rate=passes,proceed_c3=bool(passed),rows=rows,
              limitation='Projection is a finite-grid comparator; natural boundary and conditional-domain restriction apply. Process peak RSS is cumulative. Sampler reports valid-case distances with explicit coverage.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
axis=np.linspace(-4,4,81);xx,yy=np.meshgrid(axis,axis);grid=np.c_[xx.ravel(),yy.ravel()]
exact=oracle(grid).reshape(81,81,2)
fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
axes[0,0].quiver(xx[::4,::4],yy[::4,::4],exact[::4,::4,0],exact[::4,::4,1]);axes[0,0].set_title('Bayes field')
axes[1,0].plot(oracle_paths[:,:,0],oracle_paths[:,:,1],alpha=.4);axes[1,0].set_title('Oracle field iteration')
for j,kind in enumerate(KINDS,1):
    rate=.0001 if rescue else .001;model=fits[0][rate,kind]
    learned=field_batches(model,torch.tensor(grid,dtype=torch.float32)).numpy().reshape(81,81,2)
    im=axes[0,j].imshow(np.linalg.norm(learned-exact,axis=2),extent=(-4,4,-4,4),origin='lower');fig.colorbar(im,ax=axes[0,j])
    axes[0,j].set_title(kind+' error (seed 0)')
    paths=store[f'lr{rate:g}/seed0/{kind}/paths'];axes[1,j].plot(paths[:,:,0],paths[:,:,1],alpha=.4)
for ax in axes.flat:ax.set(xlim=(-4,4),ylim=(-4,4),xlabel='x',ylabel='y')
buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=130);plt.close(fig)
store['figure/png']=np.frombuffer(buffer.getvalue(),np.uint8)
store['metadata/json']=np.array(json.dumps(metadata,allow_nan=False))
store['source/python']=np.frombuffer(SOURCE,np.uint8)
store['source/c1_control_python']=np.frombuffer(c1_source,np.uint8)
store['specification/markdown']=np.array(SPEC.read_text())
with DEST.open('xb') as output:np.savez_compressed(output,**store)
print('COMPLETE '+json.dumps(dict(archive=str(DEST),sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),proceed_c3=bool(passed),gate_by_rate=passes)),flush=True)
