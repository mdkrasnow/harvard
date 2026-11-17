"""Prospective seven-fit C3 corruption-averaging ablation (specification §12).

Uses only each training context's observed label, never the known synthetic
function. Reuses the exact C3 model/trainer in an isolated namespace whose loss
binding is explicit; neither the canonical API nor running C3 source is patched.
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
from scipy.special import logsumexp
from scipy.stats import spearmanr
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM,CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
PARENT=HERE/'c3-results.npz'
DEST=HERE/'c3-mean-results.npz'
LOCK=HERE/'c3-mean-locked.npz'
PROGRESS=HERE/'c3-mean-in-progress.npz'
assert not PARENT.exists(),'This ablation must be registered/started before final C3 outcomes.'
assert not any(p.exists() for p in [DEST,LOCK,PROGRESS]),'Preserve existing mean-target evidence.'
SOURCE=Path(__file__).read_bytes()
SPEC=(HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
KAPPA,STEPS,BATCH=7.2,5000,256


def conditional_target(u,y,order=64,moments=False):
    """E[T|U=u,Y=y] for the empirical single-label conditional clean law.

    s=-log(1-g) cancels the likelihood's 1/(1-g) Jacobian. A log-distance
    upper bound resolves near-root mass; the coefficient stays in [4,20].
    """
    u,y=np.asarray(u,dtype=float).reshape(-1),np.asarray(y,dtype=float).reshape(-1)
    assert u.shape==y.shape and np.isfinite(u).all() and np.isfinite(y).all()
    delta=u-y;zero=delta==0;safe=np.where(zero,1.,delta)
    nodes,weights=np.polynomial.legendre.leggauss(order)
    knot=np.log(5.)
    upper=np.maximum(knot,np.log((abs(y)+12)/abs(safe)))
    first=np.broadcast_to(knot*(nodes+1)/2,(len(u),order))
    second=knot+(upper[:,None]-knot)*(nodes+1)/2
    s=np.concatenate((first,second),1)
    width=np.concatenate((np.full((len(u),order),knot/2),np.broadcast_to((upper[:,None]-knot)/2,(len(u),order))),1)
    with np.errstate(divide='ignore'):
        logw=-.5*(y[:,None]+safe[:,None]*np.exp(s))**2+np.log(width)+np.log(np.tile(weights,2))[None,:]
    posterior=np.exp(logw-logsumexp(logw,axis=1)[:,None])
    coefficient=np.concatenate((4*np.exp(first),np.full_like(second,20)),1)
    average=(posterior*coefficient).sum(1)
    assert average.min()>=4-1e-10 and average.max()<=20+1e-10
    field=-delta*average
    second_moment=delta**2*(posterior*coefficient**2).sum(1)
    field[zero]=0;second_moment[zero]=0
    return (field[:,None],second_moment[:,None]) if moments else field[:,None]


# Independent gamma-space quadrature, away from the singular-density root.
y_probe,u_probe=np.meshgrid(np.linspace(-4,4,9),np.linspace(-8,8,65))
y_probe,u_probe=y_probe.ravel(),u_probe.ravel()
mask=abs(y_probe-u_probe)>=.1
y_probe,u_probe=y_probe[mask],u_probe[mask]
coarse=conditional_target(u_probe,y_probe,64)
fine=conditional_target(u_probe,y_probe,128)
refinement=float(np.linalg.norm(coarse-fine)/np.linalg.norm(fine))
assert refinement<1e-5
nodes,weights=np.polynomial.legendre.leggauss(512)
g=np.r_[.4*(nodes+1),.8+.1*(nodes+1)]
w=np.r_[.4*weights,.1*weights]
logw=-np.log1p(-g)[None,:]-.5*((u_probe[:,None]-g*y_probe[:,None])/(1-g))**2+np.log(w)[None,:]
posterior=np.exp(logw-logsumexp(logw,axis=1)[:,None])
coefficient=4*np.minimum(1,5-5*g)/(1-g)
independent=((y_probe-u_probe)*(posterior*coefficient).sum(1))[:,None]
gamma_error=float(np.linalg.norm(coarse-independent)/np.linalg.norm(independent))
assert gamma_error<1e-5
near_y=np.repeat([-3.,0.,3.],5)
near_u=near_y+np.tile([-1e-6,-1e-8,0,1e-8,1e-6],3)
near=conditional_target(near_u,near_y)
near_fine=conditional_target(near_u,near_y,128)
assert np.max(abs(near-near_fine))<1e-8 and (near[near_u==near_y]==0).all()
print('PASS: conditional target quadrature/bounds/root; refinement='+str(refinement)+' independent gamma error='+str(gamma_error),flush=True)

with np.load(HERE/'c3-in-progress.npz',allow_pickle=False) as saved:
    parent_source=saved['source/python'].tobytes()
    keys=['data/fit_x','data/validation_x','data/structured/fit_y','data/structured/validation_y',
          'data/independent/fit_y','data/independent/validation_y','scaling/x_mean','scaling/x_std']
    store={k:saved[k].copy() for k in keys}
assert parent_source==(HERE/'c3.py').read_bytes()
x_mean,x_std=store['scaling/x_mean'],store['scaling/x_std']
x=torch.tensor((store['data/fit_x']-x_mean)/x_std,dtype=torch.float32)
vx=torch.tensor((store['data/validation_x']-x_mean)/x_std,dtype=torch.float32)
tasks={}
for task in ['structured','independent']:
    y,vy=store[f'data/{task}/fit_y'],store[f'data/{task}/validation_y']
    mean,std=float(y.mean()),float(y.std())
    tasks[task]=dict(y=torch.tensor((y-mean)/std,dtype=torch.float32),vy=torch.tensor((vy-mean)/std,dtype=torch.float32),mean=mean,std=std)
rows,initials=[],{}


def mean_loss(wrapper,clean,gamma,noise):
    if clean.ndim!=2 or clean.shape[1]!=1 or noise.shape!=clean.shape or gamma.shape!=clean.shape:
        raise ValueError('Expected scalar clean/noise/gamma [B,1].')
    u=gamma*clean+(1-gamma)*noise
    target=torch.tensor(conditional_target(u.detach().numpy(),clean.detach().numpy()),dtype=u.dtype)
    field=wrapper(u[:,:,None,None],gamma.flatten(),train=True).flatten(1)
    assert field.shape==target.shape==clean.shape
    return (field-target).square().mean()


# The reused trainer sees an explicit private loss binding, not a monkeypatch.
ns=dict(globals(),eqm_loss=mean_loss)
tree=ast.parse(parent_source)
for name in ['Phenotype','ConditionalTransport','fit']:
    node=next(n for n in tree.body if getattr(n,'name',None)==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_C3_'+name,'exec'),ns)
Phenotype,ConditionalTransport,fit=(ns[name] for name in ['Phenotype','ConditionalTransport','fit'])
for seed in range(3):
    torch.manual_seed(seed)
    initials[seed]={'scalar':Phenotype(ProteinScalarEqM(14,128),'scalar')}
    u=torch.tensor([[-1.],[0.],[1.],[2.]])
    torch.testing.assert_close(initials[seed]['scalar'].field(u,x[:4]),-KAPPA*u,atol=0,rtol=0)

probe=copy.deepcopy(initials[0]['scalar'])
with torch.no_grad():probe.core.energy_head.linear.weight.normal_(0,.02)
u=torch.tensor([[-.4],[.2],[.7],[-.1]])
y=tasks['structured']['y'][:4]
mean,moment=conditional_target(u.numpy(),y.numpy(),moments=True)
mean,moment=torch.tensor(mean,dtype=torch.float32),torch.tensor(moment,dtype=torch.float32)
f=probe.field(u.clone(),x[:4],train=True)
a=(f-mean).square().mean()+(moment-mean.square()).mean()
b=f.square().mean()-2*(f*mean).mean()+moment.mean()
params=[p for p in probe.parameters() if p.requires_grad]
grad1=torch.autograd.grad(a,params,retain_graph=True,allow_unused=True)
grad2=torch.autograd.grad(b,params,allow_unused=True)
torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
for ga,gb in zip(grad1,grad2):
    assert (ga is None)==(gb is None)
    if ga is not None:torch.testing.assert_close(ga,gb,atol=3e-5,rtol=3e-5)
print('PASS: expected-native/averaged loss and parameter-gradient identity; unchanged initial fields.',flush=True)

store['dependencies/c3_python']=np.frombuffer(parent_source,np.uint8)
candidates=[fit('structured',0,'scalar',rate) for rate in [.0001,.001]]
valid=[item for item in candidates if item[1]['valid_checkpoint']]
assert valid,'Neither predeclared rate produced a valid checkpoint; retain partial evidence and stop.'
model,row=min(valid,key=lambda item:(item[1]['validation_mse'],item[1]['lr'],item[1]['best_step']))
rate=row['lr'];selected={('structured',0):(model,row)}
for seed in [1,2]:selected['structured',seed]=fit('structured',seed,'scalar',rate)
for seed in [0,1,2]:selected['independent',seed]=fit('independent',seed,'scalar',rate)
locked=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/selected_state/' in k)).hexdigest()
with np.load(HERE/'c3-in-progress.npz',allow_pickle=False) as parent_progress:
    parent_count=len(json.loads(str(parent_progress['progress/json']))['rows'])
lock_meta=dict(phase='states locked before parent test read',state_sha256=locked,unix_time=time.time(),parent_fit_count=parent_count,
               parent_result_existed_at_lock=PARENT.exists(),rows=rows,selected_rate=rate)
store['lock/json']=np.array(json.dumps(lock_meta,allow_nan=False))
with LOCK.open('xb') as output:np.savez_compressed(output,**store)
lock_sha=hashlib.sha256(LOCK.read_bytes()).hexdigest()
print('LOCKED '+json.dumps(lock_meta),flush=True)
# Parent creates its filename before ZIP close; progress cleanup marks a durable archive.
while not PARENT.exists() or (HERE/'c3-in-progress.npz').exists():time.sleep(5)

# Models and validation choices are frozen. Read only contexts, then hash predictions before outcomes.
with np.load(PARENT,allow_pickle=False) as parent:
    test_x=parent['data/test_x'].copy()
tx=torch.tensor((test_x-x_mean)/x_std,dtype=torch.float32)
predictions={};prediction_seconds={}
for (task,seed),(model,row) in selected.items():
    begin=time.perf_counter()
    output=model.predict(tx).numpy() if row['valid_checkpoint'] else np.full((len(tx),1),np.nan,dtype='float32')
    prediction_seconds[task,seed]=time.perf_counter()-begin
    predictions[task,seed]=output.astype(float)*tasks[task]['std']+tasks[task]['mean']
prediction_sha=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(predictions.items()))).hexdigest()
with np.load(PARENT,allow_pickle=False) as parent:
    parent_meta=json.loads(str(parent['metadata/json']))
    truth={task:parent[f'data/{task}/test_y'].copy() for task in ['structured','independent']}
assert hashlib.sha256(parent_source).hexdigest()==parent_meta['source_sha256']
for row in rows:
    matches=[r for r in parent_meta['fit_rows'] if r['seed']==row['seed'] and r['finite_updates']]
    if row['finite_updates']:assert all(r['stream_sha256']==row['stream_sha256'] for r in matches)
scores=[]
for (task,seed),raw in predictions.items():
    true=truth[task];mask=np.isfinite(raw[:,0])
    mse=float(np.mean((raw-true)**2)) if mask.all() else None
    rho=float(spearmanr(raw[:,0],true[:,0]).statistic) if mask.all() and np.std(raw)>0 else None
    row=selected[task,seed][1]
    entry=dict(task=task,seed=seed,kind='scalar_mean',selected_fit=row['label'],coverage=float(mask.mean()),mse=mse,
               normalized_mse=mse/tasks[task]['std']**2 if mse is not None else None,spearman=rho,
               finite_case_mse=float(np.mean((raw[mask]-true[mask])**2)) if mask.any() else None,
               inference_seconds=prediction_seconds[task,seed])
    scores.append(entry);store[row['label']+'/test_prediction']=raw
    print('TEST '+json.dumps(entry),flush=True)
comparisons={}
for kind in ['mse','quadratic','potential','scalar']:
    ours=[r for r in scores if r['task']=='structured']
    control=[r for r in parent_meta['test_scores'] if r['task']=='structured' and r['kind']==kind]
    usable=len(ours)==len(control)==3 and all(r['mse'] is not None for r in ours+control)
    gain=1-np.mean([r['mse'] for r in ours])/np.mean([r['mse'] for r in control]) if usable else None
    directions=[next(r['mse'] for r in ours if r['seed']==seed)<next(r['mse'] for r in control if r['seed']==seed) for seed in range(3)] if usable else []
    comparisons[kind]=dict(mean_reduction=gain,seed_directions=directions,passed=bool(usable and gain>=.05 and all(directions)))
noise_mse=parent_meta['negative_oracle_mse']
flags=[r for r in scores if r['task']=='independent' and ((r['spearman'] is not None and abs(r['spearman'])>.1) or (r['mse'] is not None and r['mse']<=.9*noise_mse))]
coverage=len(scores)==6 and all(r['coverage']==1 for r in scores)
passed=bool(all(comparisons[k]['passed'] for k in ['mse','quadratic','potential']) and coverage and not flags and not parent_meta['negative_flags'] and not parent_meta['insufficient_headroom'])
meta=dict(stage='C3 practical corruption-averaging scalar ablation',canonical_commit=CANONICAL_COMMIT,
          source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),
          c3_source_sha256=hashlib.sha256(parent_source).hexdigest(),c3_archive_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
          fit_rows=rows,test_scores=scores,comparisons=comparisons,selected_rate=rate,steps=STEPS,batch=BATCH,
          quadrature_refinement=refinement,independent_gamma_error=gamma_error,locked_state_sha256=locked,
          locked_prediction_sha256=prediction_sha,locked_artifact_sha256=lock_sha,lock_metadata=lock_meta,
          adaptation_gate_passed=passed,negative_flags=flags,full_finite_coverage=coverage,
          protein_training_performed=False,protein_data_gate='not certified',dtype='float32',device='cpu',threads=4,
          torch=torch.__version__,numpy=np.__version__,
          limitation='Prospective single-variant development ablation. Averaging artificial corruption does not remove measurement noise. No parameterization superiority claim against unaveraged vector/dot controls.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,task in zip(axes,['structured','independent']):
    names=['mse','quadratic','potential','scalar','scalar_mean']
    for j,kind in enumerate(names):
        group=[r for r in (scores if kind=='scalar_mean' else parent_meta['test_scores']) if r['task']==task and r['kind']==kind]
        values=[r['normalized_mse'] for r in group if r['normalized_mse'] is not None]
        if values:ax.bar(j,np.mean(values),alpha=.7);ax.scatter(np.repeat(j,len(values)),values,color='black',s=12)
    ax.set_xticks(range(len(names)),names,rotation=30);ax.set(title=task+' prediction MSE (fit-label variance units)',yscale='log')
b=io.BytesIO();fig.savefig(b,format='png',dpi=130);plt.close(fig)
store['figure/png']=np.frombuffer(b.getvalue(),np.uint8)
store['source/python']=np.frombuffer(SOURCE,np.uint8)
store['specification/markdown']=np.array(SPEC.decode())
store['metadata/json']=np.array(json.dumps(meta,allow_nan=False))
with DEST.open('xb') as output:np.savez_compressed(output,**store)
for p in [LOCK,PROGRESS]:
    if p.exists():p.unlink()
print('COMPLETE '+json.dumps(dict(archive=str(DEST),sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),adaptation_gate_passed=passed,comparisons=comparisons)),flush=True)
