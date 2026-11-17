"""Paired C2 oracle-target diagnostic; see frozen specification section 10.

Reuse immutable native fits, exact initializations and training streams. Nine new
fixed-budget fits; no protein data, target-law changes, tuning or overwrite.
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
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import wasserstein_distance
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM, eqm_loss, _models, CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST = HERE/'c2-oracle-results.npz'
assert not DEST.exists(), 'Refusing to overwrite oracle diagnostic.'
SOURCE = Path(__file__).read_bytes()
SPEC = (HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
old_paths = {name:HERE/f'{name}-results.npz' for name in ['c1','c2']}
old_hashes = {name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in old_paths.items()}
with np.load(old_paths['c1'],allow_pickle=False) as saved:
    c1 = json.loads(str(saved['metadata/json']))
    c1_source = saved['source/python'].tobytes()
with np.load(old_paths['c2'],allow_pickle=False) as saved:
    c2 = json.loads(str(saved['metadata/json']))
    c2_source = saved['source/python'].tobytes()
    assert len(c2['rows']) == 9 and not c2['rescue_triggered']
    projections = {size:saved[f'projection{size}/energy'].copy() for size in [65,129]}
assert hashlib.sha256(c1_source).hexdigest() == c1['source_sha256']
assert hashlib.sha256(c2_source).hexdigest() == c2['source_sha256']
for source,name in [(c1_source,'Control'),(c2_source,'NativeModel')]:
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name == name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_'+name,'exec'))
scope = dict(np=np)
s = c2_source.decode()
exec(s[s.index('MEANS ='):s.index('# No learning')],scope)
Oracle, draws = scope['Oracle'], scope['draws']
oracle = Oracle(c2['oracle_order'])
means,covs,weights = (scope[k] for k in ['MEANS','COV','WEIGHTS'])
projection_ratio = c2['projections'][-1]['residual_over_oracle_energy']
store, models, rows, prep = {}, {}, [], []
KINDS, STEPS, BATCH = ('scalar','vector','dot'),5000,256


def field_batch(model, x):
    return torch.cat([model.field(torch.tensor(a,dtype=torch.float32)).detach()
                      for a in np.array_split(x,max(1,int(np.ceil(len(x)/2048))))]).numpy()


def risk(model,x,target):
    f = field_batch(model,x)
    relative = float(np.sum((f-target)**2)/np.sum(target**2))
    return dict(bayes_excess=relative, above_projection=relative-projection_ratio),f


def load_native(seed,kind):
    torch.manual_seed(seed)
    model = Control(ProteinScalarEqM(2,64),kind)
    prefix = f'lr0.001/seed{seed}/{kind}/state/'
    with np.load(old_paths['c2'],allow_pickle=False) as saved:
        model.load_state_dict({k[len(prefix):]:torch.from_numpy(saved[k].copy()) for k in saved.files if k.startswith(prefix)})
    return model


def compare_gradients(a,b,params):
    ga = torch.autograd.grad(a,params,allow_unused=True,retain_graph=True)
    gb = torch.autograd.grad(b,params,allow_unused=True)
    torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-6)
    for x,y in zip(ga,gb):
        assert (x is None) == (y is None)
        if x is not None:torch.testing.assert_close(x,y,atol=3e-5,rtol=3e-5)


# Check both target identities on nonzero trained states before any fitting.
arrays,_,_ = draws(np.random.default_rng(20261040),16)
z,g,e = map(torch.from_numpy,arrays)
u = g*z+(1-g)*e
_,mean,second = oracle(u.numpy(),True)
mean = torch.tensor(mean,dtype=torch.float32)
second = torch.tensor(second,dtype=torch.float32)
for kind in KINDS:
    model = load_native(0,kind)
    params = [p for p in model.parameters() if p.requires_grad]
    sampled = eqm_loss(NativeModel(model),z,g,e)
    explicit = (model.field(u.clone(),train=True)-4*torch.minimum(torch.ones_like(g),5-5*g)*(z-e)).square().mean()
    compare_gradients(sampled,explicit,params)
    f = model.field(u.clone(),train=True)
    conditional = (f-mean).square().mean()
    expected_native = f.square().mean()-2*(f*mean).mean()+second.mean()
    compare_gradients(conditional+(second-mean.square().mean(1)).mean(),expected_native,params)
print('PASS: sampled-native and conditional-expected loss/parameter-gradient identities, all three parameterizations.',flush=True)

val_arrays,_,_ = draws(np.random.default_rng(20261041),4096)
vz,vg,ve = val_arrays
val_u = vg*vz+(1-vg)*ve
val_field = oracle(val_u)
store['validation/u'],store['validation/oracle_field'] = val_u,val_field

for seed in range(3):
    torch.manual_seed(seed)
    reference = ProteinScalarEqM(2,64)
    initial_hash = hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in reference.state_dict().items()
                                          if not k.startswith('energy_head.linear.'))).hexdigest()
    assert initial_hash == c1['shared_initial_hashes'][str(seed)]
    new = {kind:Control(reference,kind) for kind in KINDS}
    inputs = np.empty((STEPS,BATCH,2),dtype='float32')
    sampled_target = np.empty_like(inputs)
    rng,digest = np.random.default_rng(seed),hashlib.sha256()
    n_drawn,n_rejected = 0,0
    for step in range(STEPS):
        arrays,n,r = draws(rng,BATCH)
        n_drawn+=n;n_rejected+=r
        for a in arrays:digest.update(a.tobytes())
        z,g,e = map(torch.from_numpy,arrays)
        inputs[step] = (g*z+(1-g)*e).numpy()
        sampled_target[step] = (4*torch.minimum(torch.ones_like(g),5-5*g)*(z-e)).numpy()
    stream_hash = digest.hexdigest()
    assert all(row['draw_sha256'] == stream_hash for row in c2['rows'] if row['seed'] == seed)
    inputs = inputs.reshape(-1,2)
    teacher = np.empty_like(inputs)
    begin = time.perf_counter()
    second_sum,variance_sum = 0.,0.
    for start in range(0,len(inputs),65536):
        x = inputs[start:start+65536]
        _,target,moment = oracle(x,True)
        teacher[start:start+len(x)] = target
        second_sum += moment.sum()
        variance_sum += (moment-np.mean(target**2,axis=1)).sum()
        if start == 0:
            fine = Oracle(128)(x[:1024])
            relative = float(np.linalg.norm(fine-target[:1024])/np.linalg.norm(fine))
            assert relative < 1e-5
        print(f'CACHE seed={seed} {min(start+65536,len(inputs))}/{len(inputs)}',flush=True)
    cache_seconds = time.perf_counter()-begin
    empirical_second = float(np.mean(sampled_target.astype(float)**2))
    exact_second = second_sum/len(inputs)
    assert abs(empirical_second-exact_second)/exact_second < .01
    prep.append(dict(seed=seed,seconds=cache_seconds,stream_sha256=stream_hash,
                     teacher_sha256=hashlib.sha256(teacher.tobytes()).hexdigest(),
                     input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
                     empirical_target_second=empirical_second,conditional_target_second=exact_second,
                     irreducible_noise=variance_sum/len(inputs),quadrature_refinement=relative))
    inputs,teacher,sampled_target = (a.reshape(STEPS,BATCH,2) for a in [inputs,teacher,sampled_target])
    for kind in KINDS:
        model = new[kind]
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        trace,finite = [],True
        begin = time.perf_counter()
        for step,(x,t,noisy) in enumerate(zip(inputs,teacher,sampled_target),1):
            x,t = torch.from_numpy(x),torch.from_numpy(t)
            opt.zero_grad(set_to_none=True)
            f = model.field(x.clone(),train=True)
            loss = (f-t).square().mean()
            if not torch.isfinite(loss):finite=False;break
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):finite=False;break
            norm = float(sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None).sqrt())
            opt.step()
            if step%250 == 0:
                raw = float((f.detach()-torch.from_numpy(noisy)).square().mean())
                trace.append([step,time.perf_counter()-begin,float(loss.detach()),raw,norm])
        seconds = time.perf_counter()-begin
        label = f'oracle/seed{seed}/{kind}'
        models[seed,'oracle',kind] = model
        row = dict(label=label,seed=seed,arm='oracle',kind=kind,finite=finite,seconds=seconds,
                   parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),stream_sha256=stream_hash,
                   max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                   validation=risk(model,val_u,val_field)[0] if finite else {'failed':True})
        rows.append(row)
        store[label+'/trace'] = np.array(trace)
        for k,v in model.state_dict().items():store[label+'/state/'+k] = v.detach().numpy().copy()
        print('FIT '+json.dumps(row),flush=True)
        native = load_native(seed,kind)
        models[seed,'native',kind] = native
        original = next(r for r in c2['rows'] if r['seed']==seed and r['kind']==kind)
        label = f'native/seed{seed}/{kind}'
        rows.append(dict(label=label,seed=seed,arm='native',kind=kind,finite=original['finite'],
                         seconds=original['seconds'],parameters=original['parameters'],stream_sha256=stream_hash,
                         reused_archive=old_hashes['c2'],validation=risk(native,val_u,val_field)[0]))
        for k,v in native.state_dict().items():store[label+'/state/'+k] = v.detach().numpy().copy()
    del inputs,teacher,sampled_target

# Every allowed new fit is locked before generating fresh final evaluation draws.
locked = hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/state/' in k)).hexdigest()
arrays,n,r = draws(np.random.default_rng(20261042),32768)
z,g,e = arrays
u = g*z+(1-g)*e
_,target,second = oracle(u,True)
store.update({'test/u':u,'test/gamma':g,'test/oracle_field':target,'test/conditional_second':second})
rng = np.random.default_rng(20261043)
parts=[]
while sum(len(p) for p in parts)<1024:
    q=rng.standard_normal((1024-sum(len(p) for p in parts),2));parts.append(q[(abs(q)<=4).all(1)])
starts=np.concatenate(parts)
store['sampler/starts']=starts


def sample(field):
    x,valid,paths=starts.copy(),np.ones(len(starts),bool),[]
    for step in range(1000):
        if step%50==0:paths.append(x[:32].copy())
        safe=np.where(valid[:,None],x,0)
        x=safe+.01*field(safe)
        valid &= np.isfinite(x).all(1)&(abs(x)<=4).all(1)
        x[~valid]=np.nan
    paths.append(x[:32].copy())
    return x,valid,np.array(paths)


rng=np.random.default_rng(20261044)
k=rng.choice(3,1024,p=weights)
reference=means[k]+np.einsum('bij,bj->bi',np.linalg.cholesky(covs)[k],rng.standard_normal((1024,2)))
directions=np.random.default_rng(20261045).standard_normal((128,2));directions/=np.linalg.norm(directions,axis=1)[:,None]
store['sampler/source_samples'],store['sampler/directions']=reference,directions


def distribution(x,valid):
    labels=np.full(len(x),-1,int)
    if not valid.any():return dict(valid_fraction=0.,component_frequencies=None,sw1=None),labels
    scores=[]
    for mean,cov,weight in zip(means,covs,weights):
        d=x[valid]-mean
        scores.append(np.log(weight)-.5*np.log(np.linalg.det(cov))-.5*np.einsum('bi,ij,bj->b',d,np.linalg.inv(cov),d))
    labels[valid]=np.argmax(scores,axis=0)
    return dict(valid_fraction=float(valid.mean()),component_frequencies=(np.bincount(labels[valid],minlength=3)/valid.sum()).tolist(),
                sw1=float(np.mean([wasserstein_distance(x[valid]@d,reference@d) for d in directions]))),labels


references={}
for name in ['bayes','projection65','projection129']:
    if name=='bayes':field=oracle
    else:
        size=int(name.replace('projection',''));axis=np.linspace(-4,4,size);dy,dx=np.gradient(projections[size],axis[1]-axis[0],edge_order=2)
        interpolation=RegularGridInterpolator((axis,axis),np.stack((-dx,-dy),axis=-1),bounds_error=False,fill_value=np.nan)
        field=lambda x:interpolation(x[:,::-1])
    end,valid,paths=sample(field)
    dist,labels=distribution(end,valid)
    references[name]=(end,valid,labels,dist)
    store[f'references/{name}/endpoints'],store[f'references/{name}/valid'],store[f'references/{name}/paths']=end,valid,paths
    print('REFERENCE '+name+' '+json.dumps(dist),flush=True)

for row in rows:
    if not row['finite']:row['field_pass']=False;row['sampler_pass']=False;continue
    model=models[row['seed'],row['arm'],row['kind']]
    result,pred=risk(model,u,target)
    row['test']=result
    store[row['label']+'/test_field']=pred
    excess=result['bayes_excess'] if row['kind']=='vector' else result['above_projection']
    row['field_pass']=bool(excess<=.05)
    end,valid,paths=sample(lambda x:field_batch(model,x))
    dist,labels=distribution(end,valid)
    result['sampler']=dist
    for name,(ref,ref_valid,ref_labels,_) in references.items():
        common=valid&ref_valid
        result[name+'_agreement']=float(np.mean(common&(labels==ref_labels)))
        result[name+'_endpoint_rmse']=float(np.sqrt(np.mean((end[common]-ref[common])**2))) if common.any() else None
    reference_name='bayes' if row['kind']=='vector' else 'projection129'
    row['sampler_pass']=bool(result[reference_name+'_agreement']>=.95 and valid.mean()>=references[reference_name][1].mean()-.05)
    store[row['label']+'/endpoints'],store[row['label']+'/valid'],store[row['label']+'/paths']=end,valid,paths
    print('TEST '+json.dumps(row),flush=True)

paired=[]
for seed in range(3):
    native=next(r for r in rows if r['seed']==seed and r['kind']=='vector' and r['arm']=='native')
    teacher=next(r for r in rows if r['seed']==seed and r['kind']=='vector' and r['arm']=='oracle')
    a,b=native['test']['bayes_excess'],teacher['test']['bayes_excess']
    paired.append(dict(seed=seed,native=a,oracle=b,reduction=1-b/a))
reduction=1-np.mean([p['oracle'] for p in paired])/np.mean([p['native'] for p in paired])
noise_supported=bool(reduction>=.25 and all(p['reduction']>0 for p in paired))
field_adequate=all(r['field_pass'] for r in rows if r['arm']=='oracle' and r['kind'] in ['scalar','vector'])
metadata=dict(stage='C2 replacement: oracle-target variance diagnostic',canonical_commit=CANONICAL_COMMIT,
              source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),
              old_archive_sha256=old_hashes,locked_state_sha256=locked,steps=STEPS,batch=BATCH,lr=.001,seeds=[0,1,2],
              dtype='float32',device='cpu',threads=4,torch=torch.__version__,numpy=np.__version__,
              oracle_preparation=prep,projection_ratio=projection_ratio,paired_vector=paired,
              mean_vector_excess_reduction=float(reduction),variance_hypothesis_supported=noise_supported,
              field_learning_adequate=bool(field_adequate),references={k:v[3] for k,v in references.items()},rows=rows,
              test_irreducible_noise=float(np.mean(second-np.mean(target**2,axis=1))),
              test_oracle_field_energy=float(np.mean(target**2)),
              limitation='Development ablation on an already studied law; exact oracle supervision is privileged and its preparation cost is additional. Sampling fidelity and source-distribution fidelity are separate from field risk.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
colors={'native':'tab:blue','oracle':'tab:orange'}
for arm,offset in [('native',-.18),('oracle',.18)]:
    for j,kind in enumerate(KINDS):
        group=[r for r in rows if r['arm']==arm and r['kind']==kind]
        axes[0,0].bar(j+offset,np.mean([r['test']['bayes_excess'] for r in group]),width=.34,color=colors[arm],label=arm if j==0 else None)
        measure='bayes_excess' if kind=='vector' else 'above_projection'
        axes[0,1].bar(j+offset,np.mean([r['test'][measure] for r in group]),width=.34,color=colors[arm])
        ref='bayes' if kind=='vector' else 'projection129'
        axes[1,0].bar(j+offset,np.mean([r['test'][ref+'_agreement'] for r in group]),width=.34,color=colors[arm])
        axes[1,1].bar(j+offset,np.mean([r['test']['sampler']['component_frequencies'][2] for r in group]),width=.34,color=colors[arm])
axes[0,0].axhline(projection_ratio,color='gray',linestyle=':',label='projection gap (scalar/dot)')
axes[0,0].set(title='Mean Bayes excess / oracle field energy',yscale='log');axes[0,0].legend()
axes[0,1].axhline(.05,color='gray',linestyle='--');axes[0,1].set_title('Mean excess over appropriate field reference')
axes[1,0].axhline(.95,color='gray',linestyle='--');axes[1,0].set(title='Mean endpoint-component agreement with reference',ylim=(0,1.05))
axes[1,1].axhline(references['bayes'][3]['component_frequencies'][2],color='gray',linestyle=':',label='Bayes oracle')
axes[1,1].set_title('Mean rare-component endpoint frequency');axes[1,1].legend()
for ax in axes.flat:ax.set_xticks(range(3),KINDS)
b=io.BytesIO();fig.savefig(b,format='png',dpi=130);plt.close(fig)
store['figure/png']=np.frombuffer(b.getvalue(),np.uint8)
store['metadata/json']=np.array(json.dumps(metadata,allow_nan=False))
store['source/python']=np.frombuffer(SOURCE,np.uint8)
store['dependencies/c1_source']=np.frombuffer(c1_source,np.uint8)
store['dependencies/c2_source']=np.frombuffer(c2_source,np.uint8)
store['specification/markdown']=np.array(SPEC.decode())
for name,p in old_paths.items():assert hashlib.sha256(p.read_bytes()).hexdigest()==old_hashes[name]
with DEST.open('xb') as f:np.savez_compressed(f,**store)
print('COMPLETE '+json.dumps(dict(archive=str(DEST),sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
                                field_learning_adequate=bool(field_adequate),variance_hypothesis_supported=noise_supported,
                                mean_vector_excess_reduction=float(reduction))),flush=True)
