"""Practical C2 Rao-Blackwell target using only each clean/corrupted pair.

Frozen nine-fit variance ablation (§13); no source-law oracle in training target.
Reuses the existing native/full-oracle controls and development evaluation pools.
"""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import log_ndtr,logsumexp
from scipy.stats import wasserstein_distance
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM,_models,CANONICAL_COMMIT
SOURCE=Path(__file__).read_bytes()
SPEC=(HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
DEST=HERE/'c2-clean-results.npz'
assert not DEST.exists(),'Refusing to overwrite practical C2 evidence.'
print('QUEUED: waiting for both C3 jobs to finish and close their archives.',flush=True)
while not all((HERE/name).exists() for name in ['c3-results.npz','c3-mean-results.npz']) or any(
    (HERE/name).exists() for name in ['c3-in-progress.npz','c3-mean-in-progress.npz']):time.sleep(5)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
BASE=HERE/'c2-oracle-results.npz'
base_hash=hashlib.sha256(BASE.read_bytes()).hexdigest()
with np.load(BASE,allow_pickle=False) as saved:
    base=json.loads(str(saved['metadata/json']))
    c1_source=saved['dependencies/c1_source'].tobytes()
    c2_source=saved['dependencies/c2_source'].tobytes()
    common_source=saved['source/python'].tobytes()
    val_u,val_target=saved['validation/u'].copy(),saved['validation/oracle_field'].copy()
    test_u,test_target=saved['test/u'].copy(),saved['test/oracle_field'].copy()
    starts=saved['sampler/starts'].copy()
    reference,directions=saved['sampler/source_samples'].copy(),saved['sampler/directions'].copy()
    references={name:(saved[f'references/{name}/endpoints'].copy(),saved[f'references/{name}/valid'].copy()) for name in base['references']}
for source,names in [(c1_source,['Control']),(common_source,['field_batch','risk','sample','distribution'])]:
    tree=ast.parse(source)
    nodes=[n for n in tree.body if getattr(n,'name',None) in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'archived_C2_helpers','exec'))
scope=dict(np=np);s=c2_source.decode();exec(s[s.index('MEANS ='):s.index('# No learning')],scope)
draws=scope['draws']
# Source constants are evaluation/simulation metadata, never arguments to clean_target.
means,covs,weights=(scope[name] for name in ['MEANS','COV','WEIGHTS'])
projection_ratio=base['projection_ratio']
RULES={n:np.polynomial.legendre.leggauss(n) for n in [64,128]}
KINDS,STEPS,BATCH=('scalar','vector','dot'),5000,256
store,rows,preparation={},[],[]


def clean_target(u,clean,order=64,moments=False):
    u,clean=np.asarray(u,dtype=float),np.asarray(clean,dtype=float)
    if u.ndim!=2 or u.shape[1]!=2 or u.shape!=clean.shape:raise ValueError('2-D paired arrays required.')
    delta=u-clean;r=np.linalg.norm(delta,axis=1)
    projection=np.divide((clean*delta).sum(1),r,out=np.zeros(len(r)),where=r>0)
    nodes,weights=RULES[order];t=3+2*nodes;w=2*weights
    log_ratio=log_ndtr(-(r[:,None]*t+projection[:,None]))-log_ndtr(-(r+projection))[:,None]
    assert log_ratio.max()<1e-9
    tail=np.exp(np.minimum(log_ratio,0))
    b=4*(1+(tail*w).sum(1))
    b2=16*(1+2*(tail*t*w).sum(1))
    assert b.min()>=4-1e-10 and b.max()<=20+1e-10
    assert np.min(b2-b*b)>-1e-8
    mean=(clean-u)*b[:,None]
    second=r*r*b2/2
    return (mean,second) if moments else mean


# Independent gamma-space posterior on training probes, not evaluation data.
arrays,_,_=draws(np.random.default_rng(20261050),2048)
z,g,e=arrays;u=g*z+(1-g)*e
f=clean_target(u,z);fine=clean_target(u,z,128)
refinement=float(np.linalg.norm(f-fine)/np.linalg.norm(fine));assert refinement<1e-5
mask=np.linalg.norm(u-z,axis=1)>.02
point,clean=u[mask],z[mask]
nodes,weights=np.polynomial.legendre.leggauss(512)
g=np.r_[.4*(nodes+1),.8+.1*(nodes+1)];w=np.r_[.4*weights,.1*weights]
difference=point[:,None,:]-g[None,:,None]*clean[:,None,:]
logw=-2*np.log1p(-g)[None,:]-.5*(difference*difference).sum(2)/(1-g)**2+np.log(w)[None,:]
posterior=np.exp(logw-logsumexp(logw,axis=1)[:,None])
b=4*np.minimum(1,5-5*g)/(1-g)
independent=(clean-point)*(posterior*b).sum(1)[:,None]
gamma_error=float(np.linalg.norm(clean_target(point,clean)-independent)/np.linalg.norm(independent));assert gamma_error<1e-5
for kind in KINDS:
    torch.manual_seed(20261050)
    model=Control(ProteinScalarEqM(2,64),kind)
    with torch.no_grad():model.core.energy_head.linear.weight.normal_(0,.02)
    mean,moment=clean_target(u[:16],z[:16],moments=True)
    mean,moment=torch.tensor(mean,dtype=torch.float32),torch.tensor(moment,dtype=torch.float32)
    field=model.field(torch.tensor(u[:16]),train=True)
    first=(field-mean).square().mean()+moment.mean()-mean.square().mean()
    second=field.square().mean()-2*(field*mean).mean()+moment.mean()
    params=[p for p in model.parameters() if p.requires_grad]
    ga=torch.autograd.grad(first,params,retain_graph=True,allow_unused=True)
    gb=torch.autograd.grad(second,params,allow_unused=True)
    torch.testing.assert_close(first,second,atol=2e-5,rtol=2e-5)
    for a,b in zip(ga,gb):
        assert (a is None)==(b is None)
        if a is not None:torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)
print('PASS: clean-pair posterior quadrature, bounds and expected-risk parameter gradients.',flush=True)
models={}
for seed in range(3):
    torch.manual_seed(seed);ref=ProteinScalarEqM(2,64)
    initial={kind:Control(ref,kind) for kind in KINDS}
    x,clean,noisy=(np.empty((STEPS,BATCH,2),dtype='float32') for _ in range(3))
    rng,digest=np.random.default_rng(seed),hashlib.sha256()
    for step in range(STEPS):
        arrays,_,_=draws(rng,BATCH)
        for a in arrays:digest.update(a.tobytes())
        z,g,e=map(torch.from_numpy,arrays)
        x[step]=(g*z+(1-g)*e).numpy();clean[step]=z.numpy()
        noisy[step]=(4*torch.minimum(torch.ones_like(g),5-5*g)*(z-e)).numpy()
    assert digest.hexdigest()==base['oracle_preparation'][seed]['stream_sha256']
    x,clean=x.reshape(-1,2),clean.reshape(-1,2)
    target=np.empty_like(x);second_sum,variance_sum=0.,0.;begin=time.perf_counter()
    for start in range(0,len(x),8192):
        end=min(start+8192,len(x));mean,moment=clean_target(x[start:end],clean[start:end],moments=True)
        target[start:end]=mean;second_sum+=moment.sum();variance_sum+=(moment-np.mean(mean**2,axis=1)).sum()
    conditional_second=second_sum/len(x);empirical=float(np.mean(noisy.astype(float)**2))
    assert abs(conditional_second-empirical)/conditional_second<.01
    preparation.append(dict(seed=seed,seconds=time.perf_counter()-begin,stream_sha256=digest.hexdigest(),
                            target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                            expected_target_second=conditional_second,empirical_target_second=empirical,
                            removed_conditional_target_variance=variance_sum/len(x)))
    x,target,noisy=x.reshape(STEPS,BATCH,2),target.reshape(STEPS,BATCH,2),noisy.reshape(STEPS,BATCH,2)
    del clean
    for kind in KINDS:
        model=initial[kind];opt=torch.optim.Adam(model.parameters(),lr=.001);trace=[];finite=True;begin=time.perf_counter()
        for step,(point,y,raw_y) in enumerate(zip(x,target,noisy),1):
            point,y=torch.from_numpy(point),torch.from_numpy(y)
            opt.zero_grad(set_to_none=True)
            field=model.field(point.clone(),train=True);loss=(field-y).square().mean()
            if not torch.isfinite(loss):finite=False;break
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):finite=False;break
            opt.step()
            if step%250==0:trace.append([step,time.perf_counter()-begin,float(loss.detach()),float((field.detach()-torch.from_numpy(raw_y)).square().mean())])
        tag=f'clean_mean/seed{seed}/{kind}';models[seed,kind]=model
        row=dict(label=tag,arm='clean_mean',kind=kind,seed=seed,finite=finite,seconds=time.perf_counter()-begin,
                 parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 stream_sha256=digest.hexdigest(),validation=risk(model,val_u,val_target)[0] if finite else {'failed':True})
        rows.append(row);store[tag+'/trace']=np.array(trace)
        for name,value in model.state_dict().items():store[tag+'/state/'+name]=value.detach().numpy().copy()
        print('FIT '+json.dumps(row),flush=True)
    del x,target,noisy
locked=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/state/' in k)).hexdigest()
reference_labels={name:distribution(end,valid)[1] for name,(end,valid) in references.items()}
for row in rows:
    if not row['finite']:row['field_pass']=False;row['sampler_pass']=False;continue
    model=models[row['seed'],row['kind']]
    result,field=risk(model,test_u,test_target);row['test']=result
    measure='bayes_excess' if row['kind']=='vector' else 'above_projection'
    row['field_pass']=bool(result[measure]<=.05)
    end,valid,paths=sample(lambda a:field_batch(model,a))
    dist,labels=distribution(end,valid);result['sampler']=dist
    for name,(ref,ref_valid) in references.items():
        common=valid&ref_valid
        result[name+'_agreement']=float(np.mean(common&(labels==reference_labels[name])))
        result[name+'_endpoint_rmse']=float(np.sqrt(np.mean((end[common]-ref[common])**2))) if common.any() else None
    refname='bayes' if row['kind']=='vector' else 'projection129'
    row['sampler_pass']=bool(result[refname+'_agreement']>=.95 and valid.mean()>=references[refname][1].mean()-.05)
    store[row['label']+'/test_field'],store[row['label']+'/endpoints']=field,end
    store[row['label']+'/valid'],store[row['label']+'/paths']=valid,paths
    print('TEST '+json.dumps(row),flush=True)
paired=[]
for seed in range(3):
    ours=next(r for r in rows if r['seed']==seed and r['kind']=='vector')
    native=next(r for r in base['rows'] if r['seed']==seed and r['kind']=='vector' and r['arm']=='native')
    paired.append(dict(seed=seed,native=native['test']['bayes_excess'],clean_mean=ours.get('test',{}).get('bayes_excess')))
usable=all(p['clean_mean'] is not None for p in paired)
reduction=1-np.mean([p['clean_mean'] for p in paired])/np.mean([p['native'] for p in paired]) if usable else None
passed=bool(all(r['field_pass'] for r in rows))
meta=dict(stage='C2 practical clean-conditioned averaging',canonical_commit=CANONICAL_COMMIT,
          source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),
          c2_oracle_archive_sha256=base_hash,locked_state_sha256=locked,rows=rows,preparation=preparation,
          steps=STEPS,batch=BATCH,seeds=[0,1,2],lr=.001,dtype='float32',device='cpu',threads=4,
          quadrature_refinement=refinement,independent_gamma_error=gamma_error,practical_field_gate_passed=passed,
          paired_vector=paired,mean_vector_excess_reduction=reduction,training_target_uses_source_prior=False,
          limitation='Single predeclared variance ablation on the existing development fixture; no fresh-confirmatory claim. Field accuracy and mode coverage are separate. The stable survival-ratio implementation is specific to D=2.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
for ax,kind in zip(axes,KINDS):
    for j,arm in enumerate(['native','clean_mean','oracle']):
        group=[r for r in (rows if arm=='clean_mean' else base['rows']) if r['kind']==kind and r['arm']==arm]
        measure='bayes_excess' if kind=='vector' else 'above_projection'
        vals=[r['test'][measure] for r in group if 'test' in r]
        if vals:ax.bar(j,np.mean(vals),alpha=.7);ax.scatter(np.repeat(j,len(vals)),vals,color='black',s=12)
    ax.axhline(.05,linestyle='--',color='gray');ax.set_xticks(range(3),['sampled','clean mean','full oracle'],rotation=25)
    ax.set_title(kind+' excess over attainable reference')
b=io.BytesIO();fig.savefig(b,format='png',dpi=130);plt.close(fig)
store['figure/png']=np.frombuffer(b.getvalue(),np.uint8)
store['source/python']=np.frombuffer(SOURCE,np.uint8)
store['dependencies/c1_source']=np.frombuffer(c1_source,np.uint8)
store['dependencies/c2_source']=np.frombuffer(c2_source,np.uint8)
store['dependencies/c2_oracle_source']=np.frombuffer(common_source,np.uint8)
store['specification/markdown']=np.array(SPEC.decode())
store['metadata/json']=np.array(json.dumps(meta,allow_nan=False))
assert hashlib.sha256(BASE.read_bytes()).hexdigest()==base_hash
with DEST.open('xb') as output:np.savez_compressed(output,**store)
print('COMPLETE '+json.dumps(dict(archive=str(DEST),sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),practical_field_gate_passed=passed,mean_vector_excess_reduction=reduction)),flush=True)
