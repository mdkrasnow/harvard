"""Frozen C3 conditional-phenotype comparison; no protein measurements.

Six methods, bounded two-rate seed-0 selection, paired seeds and one independent-
label control. Requires adequate field learning in the C2 oracle diagnostic.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM,eqm_loss,CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST=HERE/'c3-results.npz'
assert not DEST.exists(),'Refusing to overwrite C3 evidence.'
PROGRESS=HERE/'c3-in-progress.npz'
assert not PROGRESS.exists(),'Preserve prior partial C3 evidence before any new execution.'
SOURCE=Path(__file__).read_bytes()
SPEC=(HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
C2PATH=HERE/'c2-oracle-results.npz'
with np.load(C2PATH,allow_pickle=False) as saved:
    c2=json.loads(str(saved['metadata/json']))
    assert c2['field_learning_adequate'],'C3 blocked: inadequate scalar/positive-control field learning.'
    assert hashlib.sha256(saved['source/python'].tobytes()).hexdigest()==c2['source_sha256']
KINDS=('mse','quadratic','potential','scalar','vector','dot')
KAPPA,STEPS,BATCH=7.2,5000,256
store,rows,selected,initials={ },[],{},{}


class Phenotype(nn.Module):
    def __init__(self,reference,kind):
        super().__init__();self.kind=kind;self.core=copy.deepcopy(reference)
        if kind in ('mse','quadratic'):
            self.core.x_embedder[0]=nn.Linear(13,128)
            with torch.no_grad():
                self.core.x_embedder[0].weight.copy_(reference.x_embedder[0].weight[:,1:])
                self.core.x_embedder[0].bias.copy_(reference.x_embedder[0].bias)

    def f(self,z):return self.core.energy(z)[:,None]

    def residual(self,u,z):return self.core.energy(torch.cat((u,z),1))[:,None]

    def energy(self,u,z):
        if self.kind=='quadratic':return .5*KAPPA*(u-self.f(z)).square()
        r=self.residual(u,z)
        return .5*KAPPA*u.square()-u*r if self.kind=='dot' else .5*KAPPA*u.square()+r

    def field(self,u,z,train=False):
        if self.kind=='quadratic':return KAPPA*(self.f(z)-u)
        if self.kind=='vector':return -KAPPA*u+self.residual(u,z)
        with torch.enable_grad():
            if self.kind=='dot':
                u=u.detach().clone().requires_grad_(True)
                return -torch.autograd.grad(self.energy(u,z).sum(),u,create_graph=train)[0]
            return -KAPPA*u+self.core(torch.cat((u,z),1),train=train)[:,:1]

    def predict(self,z):
        with torch.no_grad():
            if self.kind in ('mse','quadratic'):return self.f(z).detach()
            output=[]
            for chunk in z.split(256):
                u=z.new_zeros(len(chunk),1)
                for _ in range(64):u=(u+.05*self.field(u,chunk)).detach()
                output.append(u)
            return torch.cat(output)


class ConditionalTransport(nn.Module):
    def __init__(self,model):super().__init__();self.model=model;self.context=None
    def forward(self,u,t=None,train=False,**kwargs):
        assert self.context is not None
        return self.model.field(u.flatten(1),self.context,train=train)[:,:,None,None]


rng=np.random.default_rng(20261026)
a,r=np.linalg.qr(rng.standard_normal((13,2)));a*=np.sign(np.diag(r))[None,:]
store['generator/A']=a


def dataset(seed,n):
    rng=np.random.default_rng(seed)
    h=np.array([[-1.,0.],[1.,0.]])[rng.integers(2,size=n)]+np.sqrt(.1)*rng.standard_normal((n,2))
    z=h@a.T+.05*rng.standard_normal((n,13))
    v=z@a
    y=np.sin(2*v[:,0])+.5*v[:,0]*v[:,1]+.2*v[:,1]**2
    return z,y[:,None]


raw_x,raw_y=dataset(20261027,64)
raw_vx,raw_vy=dataset(20261029,64)
x_mean,x_std=raw_x.mean(0),raw_x.std(0)
assert (x_std>0).all()
x=torch.tensor((raw_x-x_mean)/x_std,dtype=torch.float32)
vx=torch.tensor((raw_vx-x_mean)/x_std,dtype=torch.float32)
negative_rng=np.random.default_rng(20261031)
negative_y,negative_vy=negative_rng.standard_normal((64,1)),negative_rng.standard_normal((64,1))
tasks={}
for task,y,vy in [('structured',raw_y,raw_vy),('independent',negative_y,negative_vy)]:
    mean,std=float(y.mean()),float(y.std())
    assert std>0
    tasks[task]=dict(y=torch.tensor((y-mean)/std,dtype=torch.float32),vy=torch.tensor((vy-mean)/std,dtype=torch.float32),mean=mean,std=std)
    store[f'data/{task}/fit_y'],store[f'data/{task}/validation_y']=y,vy
store.update({'data/fit_x':raw_x,'data/validation_x':raw_vx,'scaling/x_mean':x_mean,'scaling/x_std':x_std})

for seed in range(3):
    torch.manual_seed(seed)
    ref=ProteinScalarEqM(14,128)
    initials[seed]={kind:Phenotype(ref,kind) for kind in KINDS}
    for kind,model in initials[seed].items():
        for name,value in ref.state_dict().items():
            actual=model.core.state_dict()[name]
            expected=value[:,1:] if kind in ('mse','quadratic') and name=='x_embedder.0.weight' else value
            assert torch.equal(actual,expected),(seed,kind,name)
        with torch.no_grad():assert torch.count_nonzero(model.predict(vx[:4]))==0
        if kind!='mse':
            u=torch.tensor([[-1.],[0.],[1.],[2.]])
            torch.testing.assert_close(model.field(u,x[:4]),-KAPPA*u,atol=0,rtol=0)
print('PASS: shared initial tensors, equal initial fields and predictions for all methods/seeds.',flush=True)

# Fixed-draw scalar-coordinate loss and trainable-parameter gradients, no context-coordinate averaging.
u=torch.tensor([[-.4],[.2],[.7],[-.1]])
z=x[:4];g=torch.tensor([[.1],[.3],[.6],[.9]]);noise=torch.tensor([[.2],[-.5],[.1],[.9]])
y=tasks['structured']['y'][:4]
for kind in ('quadratic','scalar','vector','dot'):
    model=copy.deepcopy(initials[0][kind])
    torch.manual_seed(20261040)
    with torch.no_grad():model.core.energy_head.linear.weight.normal_(0,.02)
    wrapper=ConditionalTransport(model);wrapper.context=z
    native=eqm_loss(wrapper,y,g,noise)/KAPPA**2
    point=g*y+(1-g)*noise
    target=4*torch.minimum(torch.ones_like(g),5-5*g)*(y-noise)
    manual=(model.field(point.clone(),z,train=True)-target).square().mean()/KAPPA**2
    params=[p for p in model.parameters() if p.requires_grad]
    first=torch.autograd.grad(native,params,allow_unused=True)
    second=torch.autograd.grad(manual,params,allow_unused=True)
    torch.testing.assert_close(native,manual,atol=2e-6,rtol=2e-5)
    for p,q in zip(first,second):
        assert (p is None)==(q is None)
        if p is not None:torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-5)
    if kind!='vector':
        probe=u.clone().requires_grad_(True)
        energy=model.energy(probe,z)
        gauge=.2*z[:,:1]+.3
        plain=-torch.autograd.grad(energy.sum(),probe,retain_graph=True)[0]
        shifted=-torch.autograd.grad((energy+gauge).sum(),probe)[0]
        torch.testing.assert_close(plain,shifted)
        torch.testing.assert_close(plain,model.field(u.clone(),z),atol=2e-5,rtol=2e-5)
print('PASS: scalar-coordinate native losses/parameter gradients, energy/field signs and conditional gauge invariance.',flush=True)


def fit(task,seed,kind,rate):
    model=copy.deepcopy(initials[seed][kind])
    wrapper=ConditionalTransport(model)
    opt=torch.optim.Adam(model.parameters(),lr=rate)
    rng,digest=np.random.default_rng(seed),hashlib.sha256()
    y,vy=tasks[task]['y'],tasks[task]['vy']
    trace,best,best_score,best_step=[],None,None,None
    finite=True;begin=time.perf_counter();inference_seconds=0.
    first_gradient=None
    for step in range(1,STEPS+1):
        ids=rng.integers(64,size=BATCH)
        gamma=rng.uniform(0,1,(BATCH,1)).astype('float32')
        epsilon=rng.standard_normal((BATCH,1)).astype('float32')
        for array in [ids,gamma,epsilon]:digest.update(array.tobytes())
        z,label=x[ids],y[ids]
        gamma,epsilon=torch.from_numpy(gamma),torch.from_numpy(epsilon)
        wrapper.context=z
        opt.zero_grad(set_to_none=True)
        if kind=='mse':raw=(model.f(z)-label).square().mean();loss=raw
        elif kind=='potential':
            u=gamma*label+(1-gamma)*epsilon
            relative=model.energy(u,z)-model.energy(torch.zeros_like(u),z)
            target=.5*KAPPA*((u-label).square()-label.square())
            raw=(relative-target).square().mean();loss=raw/KAPPA**2
        else:raw=eqm_loss(wrapper,label,gamma,epsilon);loss=raw/KAPPA**2
        if not torch.isfinite(loss):finite=False;break
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):finite=False;break
        norm=float(sum(p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None).sqrt())
        if first_gradient is None:first_gradient=norm
        opt.step()
        if step%250==0:
            t=time.perf_counter();prediction=model.predict(vx);inference_seconds+=time.perf_counter()-t
            coverage=float(torch.isfinite(prediction).float().mean())
            score=float((prediction.double()-vy.double()).square().mean()) if coverage==1 else None
            if score is not None and np.isfinite(score) and (best_score is None or score<best_score):
                best_score,best_step=score,step
                best={k:v.detach().clone() for k,v in model.state_dict().items()}
            trace.append([step,time.perf_counter()-begin,float(loss.detach()),float(raw.detach()),norm,score,coverage])
    seconds=time.perf_counter()-begin
    tag=f'{task}/seed{seed}/{kind}/lr{rate:g}'
    row=dict(label=tag,task=task,seed=seed,kind=kind,lr=rate,finite_updates=finite,
             valid_checkpoint=best is not None,best_step=best_step,validation_mse=best_score,
             seconds=seconds,validation_inference_seconds=inference_seconds,first_gradient_norm=first_gradient,
             stream_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
             max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    rows.append(row)
    # JSON retains null failed validation values without object arrays.
    store[tag+'/trace_json']=np.array(json.dumps(trace,allow_nan=False))
    for key,value in model.state_dict().items():store[tag+'/last_state/'+key]=value.detach().numpy().copy()
    if best is not None:
        model.load_state_dict(best)
        for key,value in best.items():store[tag+'/selected_state/'+key]=value.numpy().copy()
    # Keep completed fits durable during the long comparison, without a second result ledger.
    payload=dict(store)
    payload['progress/json']=np.array(json.dumps(dict(phase='fitting',rows=rows),allow_nan=False))
    payload['source/python']=np.frombuffer(SOURCE,np.uint8)
    payload['specification/markdown']=np.array(SPEC.decode())
    temporary=PROGRESS.with_suffix('.npz.tmp')
    with temporary.open('wb') as output:np.savez_compressed(output,**payload)
    temporary.replace(PROGRESS)
    print('FIT '+json.dumps(row),flush=True)
    return model,row


rates={}
for kind in KINDS:
    candidates=[fit('structured',0,kind,rate) for rate in [.0001,.001]]
    valid=[item for item in candidates if item[1]['valid_checkpoint']]
    if valid:
        model,row=min(valid,key=lambda item:(item[1]['validation_mse'],item[1]['lr'],item[1]['best_step']))
        rates[kind]=row['lr'];selected['structured',0,kind]=(model,row)
    else:rates[kind]=None
    for seed in [1,2]:
        if rates[kind] is not None:selected['structured',seed,kind]=fit('structured',seed,kind,rates[kind])
for seed in range(3):
    for kind in KINDS:
        if rates[kind] is not None:selected['independent',seed,kind]=fit('independent',seed,kind,rates[kind])
for seed in range(3):
    complete=[r for r in rows if r['seed']==seed and r['finite_updates']]
    assert len({r['stream_sha256'] for r in complete})<=1
locked=hashlib.sha256(b''.join(value.tobytes() for key,value in sorted(store.items()) if '/selected_state/' in key)).hexdigest()

# No final structured or negative-control test values exist before all fits lock.
test_x,test_y=dataset(20261030,4096)
negative_test=negative_rng.standard_normal((4096,1))
tx=torch.tensor((test_x-x_mean)/x_std,dtype=torch.float32)
store['data/test_x']=test_x
store['data/structured/test_y'],store['data/independent/test_y']=test_y,negative_test
scores=[]
for (task,seed,kind),(model,row) in selected.items():
    t=time.perf_counter()
    prediction=model.predict(tx).numpy() if row['valid_checkpoint'] else np.full((len(tx),1),np.nan,dtype='float32')
    seconds=time.perf_counter()-t
    raw=prediction.astype(float)*tasks[task]['std']+tasks[task]['mean']
    true=test_y if task=='structured' else negative_test
    mask=np.isfinite(raw[:,0]);coverage=float(mask.mean())
    mse=float(np.mean((raw-true)**2)) if mask.all() else None
    rho=float(spearmanr(raw[:,0],true[:,0]).statistic) if mask.all() and np.std(raw)>0 else None
    finite_mse=float(np.mean((raw[mask]-true[mask])**2)) if mask.any() else None
    entry=dict(task=task,seed=seed,kind=kind,selected_fit=row['label'],coverage=coverage,mse=mse,
               normalized_mse=mse/tasks[task]['std']**2 if mse is not None else None,spearman=rho,
               finite_case_mse=finite_mse,inference_seconds=seconds)
    scores.append(entry);store[row['label']+'/test_prediction']=raw
    # Fixed-context root profiles are training-only diagnostics, never used for model choice.
    if row['valid_checkpoint'] and kind not in ('mse','quadratic'):
        roots=[]
        for start in [-2.,-1.,0.,1.,2.]:
            u=torch.full((64,1),start)
            with torch.no_grad():
                for _ in range(64):u=(u+.05*model.field(u,x)).detach()
            roots.append(u.numpy())
        store[row['label']+'/fit_context_roots']=np.array(roots)
        with torch.no_grad():residual=model.field(torch.tensor(prediction),tx).detach().numpy()
        store[row['label']+'/terminal_field']=residual
    print('TEST '+json.dumps(entry),flush=True)


def group(task,kind):return [r for r in scores if r['task']==task and r['kind']==kind]


comparisons={};structured_pass=True
scalar=group('structured','scalar')
for control in ['mse','quadratic','potential']:
    baseline=group('structured',control)
    usable=len(scalar)==len(baseline)==3 and all(r['mse'] is not None for r in scalar+baseline)
    if usable:
        mean_gain=1-np.mean([r['mse'] for r in scalar])/np.mean([r['mse'] for r in baseline])
        directions=[next(r['mse'] for r in scalar if r['seed']==seed)<next(r['mse'] for r in baseline if r['seed']==seed) for seed in range(3)]
        passed=bool(mean_gain>=.05 and all(directions))
    else:mean_gain=None;directions=[];passed=False
    comparisons[control]=dict(mean_reduction=mean_gain,seed_directions=directions,passed=passed)
    structured_pass &= passed
mse_rows=group('structured','mse')
headroom_insufficient=bool(len(mse_rows)==3 and all(r['normalized_mse'] is not None for r in mse_rows) and np.mean([r['normalized_mse'] for r in mse_rows])<=1e-4)
negative_oracle_mse=float(np.mean(negative_test**2))
negative_flags=[]
for entry in scores:
    if entry['task']=='independent' and ((entry['spearman'] is not None and abs(entry['spearman'])>.1) or (entry['mse'] is not None and entry['mse']<=.9*negative_oracle_mse)):
        negative_flags.append(entry)
all_covered=len(scores)==36 and all(r['coverage']==1 for r in scores)
passed=bool(structured_pass and not headroom_insufficient and not negative_flags and all_covered)
metadata=dict(stage='C3 synthetic conditional phenotype',canonical_commit=CANONICAL_COMMIT,
              source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),
              c2_oracle_archive_sha256=hashlib.sha256(C2PATH.read_bytes()).hexdigest(),locked_state_sha256=locked,
              kinds=KINDS,steps=STEPS,batch=BATCH,seeds=[0,1,2],dtype='float32',device='cpu',threads=4,kappa=KAPPA,
              selected_rates=rates,fit_rows=rows,test_scores=scores,comparisons=comparisons,
              scaling={task:{k:v for k,v in data.items() if k in ['mean','std']} for task,data in tasks.items()},
              insufficient_headroom=headroom_insufficient,negative_oracle_mse=negative_oracle_mse,
              negative_flags=negative_flags,full_finite_coverage=all_covered,adaptation_gate_passed=passed,
              protein_data_gate='not certified',protein_training_performed=False,
              limitation='One synthetic function and one fixed labeled subset; optimization seeds are not biological replication. Conditional phenotype energy is not a scalar protein fitness energy. No protected protein outcomes consumed.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
for ax,task in zip(axes[:2],['structured','independent']):
    for j,kind in enumerate(KINDS):
        vals=[r['normalized_mse'] for r in group(task,kind) if r['normalized_mse'] is not None]
        if vals:ax.bar(j,np.mean(vals),alpha=.7);ax.scatter(np.repeat(j,len(vals)),vals,color='black',s=12)
    ax.set_xticks(range(6),KINDS,rotation=30);ax.set(title=task+' normalized prediction MSE',yscale='log')
for kind in KINDS:
    result=next((r for r in scores if r['task']=='structured' and r['seed']==0 and r['kind']==kind),None)
    if result:
        pred=store[result['selected_fit']+'/test_prediction'][:128,0]
        axes[2].scatter(test_y[:128,0],pred,s=8,alpha=.5,label=kind)
axes[2].set(title='Structured seed 0, fixed first 128 test points',xlabel='True phenotype',ylabel='Predicted phenotype');axes[2].legend(fontsize=7)
b=io.BytesIO();fig.savefig(b,format='png',dpi=130);plt.close(fig)
store['figure/png']=np.frombuffer(b.getvalue(),np.uint8)
store['source/python']=np.frombuffer(SOURCE,np.uint8)
store['specification/markdown']=np.array(SPEC.decode())
store['metadata/json']=np.array(json.dumps(metadata,allow_nan=False))
with DEST.open('xb') as output:np.savez_compressed(output,**store)
if PROGRESS.exists():PROGRESS.unlink()
print('COMPLETE '+json.dumps(dict(archive=str(DEST),sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),adaptation_gate_passed=passed,comparisons=comparisons)),flush=True)
