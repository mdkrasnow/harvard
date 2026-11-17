"""Fixed labeled-subset replication of C3, specification section 17.

Reuses archived model/trainer/target declarations. No new method, tuning sweep,
protein measurements, or modification of completed experimental gates.
"""
import ast
import copy
import hashlib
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
from scalar_eqm import ProteinScalarEqM,eqm_loss,CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST=HERE/'c3-replication.npz'
PROGRESS=HERE/'c3-replication-progress.npz'
LOCK=HERE/'c3-replication-locked.npz'
assert not any(p.exists() for p in [DEST,PROGRESS,LOCK]),'Preserve existing replication evidence.'
SOURCE=Path(__file__).read_bytes()
SPEC=(HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
KAPPA,STEPS,BATCH=7.2,5000,256
KINDS=('mse','quadratic','potential','scalar','vector','dot','scalar_mean')
store,rows,initials,tasks,selected={ },[],{ },{ },{ }
source_hashes={}
for key,name in [('c3','c3-results.npz'),('mean','c3-mean-results.npz')]:
    with np.load(HERE/name,allow_pickle=False) as z:
        source=z['source/python'].tobytes();meta=json.loads(str(z['metadata/json']))
        assert hashlib.sha256(source).hexdigest()==meta['source_sha256']
        store['dependencies/'+key+'_python']=np.frombuffer(source,np.uint8)
        source_hashes[name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        if key=='c3':
            a=z['generator/A'].copy();parent_source=source
            assert set(meta['selected_rates'].values())=={.001}
        else:mean_source=source;assert meta['selected_rate']==.001
store['generator/A']=a


def declarations(source,names,namespace):
    tree=ast.parse(source)
    for name in names:
        node=next(n for n in tree.body if getattr(n,'name',None)==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_'+name,'exec'),namespace)


native=dict(globals())
declarations(parent_source,['Phenotype','ConditionalTransport','dataset','fit'],native)
mean=dict(native)
declarations(mean_source,['conditional_target','mean_loss'],mean)
mean['eqm_loss']=mean['mean_loss']
declarations(parent_source,['fit'],mean)
Phenotype,dataset=native['Phenotype'],native['dataset']
for seed in range(3):
    torch.manual_seed(seed);reference=ProteinScalarEqM(14,128)
    initials[seed]={kind:Phenotype(reference,'scalar' if kind=='scalar_mean' else kind) for kind in KINDS}
    for kind,model in initials[seed].items():
        for name,value in reference.state_dict().items():
            expected=value[:,1:] if kind in ['mse','quadratic'] and name=='x_embedder.0.weight' else value
            assert torch.equal(model.core.state_dict()[name],expected),(seed,kind,name)

# Fixed-draw equivalence of the quadratic null to augmented ordinary regression.
probe=copy.deepcopy(initials[0]['quadratic']);torch.manual_seed(20261060)
with torch.no_grad():probe.core.energy_head.linear.weight.normal_(0,.02)
z=torch.randn(8,13);y=torch.randn(8,1);g=torch.rand(8,1);noise=torch.randn(8,1)
u=g*y+(1-g)*noise;c=4*torch.minimum(torch.ones_like(g),5-5*g)
raw=((KAPPA*(probe.f(z)-u)-c*(y-noise))**2).mean()/KAPPA**2
augmented=((probe.f(z)-(u+c*(y-noise)/KAPPA))**2).mean()
parameters=[p for p in probe.parameters() if p.requires_grad]
first=torch.autograd.grad(raw,parameters,allow_unused=True)
second=torch.autograd.grad(augmented,parameters,allow_unused=True)
torch.testing.assert_close(raw,augmented,atol=2e-6,rtol=2e-5)
for left,right in zip(first,second):
    assert (left is None)==(right is None)
    if left is not None:torch.testing.assert_close(left,right,atol=3e-6,rtol=3e-5)
q64=mean['conditional_target'](u.numpy(),y.numpy(),64)
q128=mean['conditional_target'](u.numpy(),y.numpy(),128)
assert np.linalg.norm(q64-q128)/max(np.linalg.norm(q128),1e-12)<1e-5
print('PASS: archived declarations, paired initial tensors, quadratic loss/all gradients, averaged-target quadrature.',flush=True)

for replication in range(3):
    base=20261060+10*replication
    raw_x,raw_y=dataset(base+1,64);raw_vx,raw_vy=dataset(base+2,64)
    x_mean,x_std=raw_x.mean(0),raw_x.std(0);assert (x_std>0).all()
    x=torch.tensor((raw_x-x_mean)/x_std,dtype=torch.float32)
    vx=torch.tensor((raw_vx-x_mean)/x_std,dtype=torch.float32)
    prefix=f'subset{replication}'
    store[prefix+'/fit_x'],store[prefix+'/validation_x']=raw_x,raw_vx
    store[prefix+'/x_mean'],store[prefix+'/x_std']=x_mean,x_std
    negative_rng=np.random.default_rng(base+4)
    negative_y,negative_vy=negative_rng.standard_normal((64,1)),negative_rng.standard_normal((64,1))
    for task,y,vy in [('structured',raw_y,raw_vy),('independent',negative_y,negative_vy)]:
        task_name=prefix+'/'+task;location,std=float(y.mean()),float(y.std());assert std>0
        tasks[task_name]=dict(y=torch.tensor((y-location)/std,dtype=torch.float32),vy=torch.tensor((vy-location)/std,dtype=torch.float32),mean=location,std=std)
        store[task_name+'/fit_y'],store[task_name+'/validation_y']=y,vy
    for namespace in [native,mean]:namespace.update(x=x,vx=vx,tasks=tasks,initials=initials,store=store,rows=rows)
    for task,seeds in [('structured',range(3)),('independent',[0])]:
        for seed in seeds:
            for kind in KINDS:
                namespace=mean if kind=='scalar_mean' else native
                model,row=namespace['fit'](prefix+'/'+task,seed,kind,.001)
                selected[replication,task,seed,kind]=(model,row)
    print('SUBSET_COMPLETE',replication,'fits',len(rows),flush=True)
assert len(rows)==84
# All selected model states are fixed before any new final contexts/labels exist.
locked=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/selected_state/' in k)).hexdigest()
lock=dict(phase='all 84 fits finished before test generation',unix_time=time.time(),locked_state_sha256=locked,fit_count=len(rows))
store['lock/json']=np.array(json.dumps(lock,allow_nan=False))
with LOCK.open('xb') as output:np.savez_compressed(output,**store)
lock_hash=hashlib.sha256(LOCK.read_bytes()).hexdigest()
print('LOCKED',json.dumps(lock),flush=True)

# Store prediction arrays and hash them before reading any new test outcomes for scoring.
predictions,truth,scoring_times={ },{ },{ }
for replication in range(3):
    base=20261060+10*replication;prefix=f'subset{replication}'
    test_x,test_y=dataset(base+3,4096)
    store[prefix+'/test_x']=test_x
    truth[replication,'structured']=test_y
    negative_rng=np.random.default_rng(base+4)
    negative_rng.standard_normal((64,1));negative_rng.standard_normal((64,1))
    truth[replication,'independent']=negative_rng.standard_normal((4096,1))
    tx=torch.tensor((test_x-store[prefix+'/x_mean'])/store[prefix+'/x_std'],dtype=torch.float32)
    for (r,task,seed,kind),(model,row) in selected.items():
        if r!=replication:continue
        begin=time.perf_counter()
        prediction=model.predict(tx).numpy() if row['valid_checkpoint'] else np.full((4096,1),np.nan)
        scaling=tasks[prefix+'/'+task]
        predictions[r,task,seed,kind]=prediction.astype(float)*scaling['std']+scaling['mean']
        scoring_times[r,task,seed,kind]=time.perf_counter()-begin
prediction_hash=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(predictions.items()))).hexdigest()
scores=[];flags=[]
for (replication,task,seed,kind),prediction in sorted(predictions.items()):
    true=truth[replication,task];row=selected[replication,task,seed,kind][1]
    scaling=tasks[f'subset{replication}/'+task];mask=np.isfinite(prediction[:,0]);coverage=float(mask.mean())
    mse=float(np.mean((prediction-true)**2)) if mask.all() else None
    rho=float(spearmanr(prediction[:,0],true[:,0]).statistic) if mask.all() and np.std(prediction)>0 else None
    result=dict(replication=replication,task=task,seed=seed,kind=kind,selected_fit=row['label'],mse=mse,
        normalized_mse=mse/scaling['std']**2 if mse is not None else None,spearman=rho,coverage=coverage,
        finite_case_mse=float(np.mean((prediction[mask]-true[mask])**2)) if mask.any() else None,
        inference_seconds=scoring_times[replication,task,seed,kind])
    if task=='independent' and ((rho is not None and abs(rho)>.1) or (mse is not None and mse<=.9*float(np.mean(true**2)))):flags.append(result)
    scores.append(result);store[row['label']+'/test_prediction']=prediction
for (replication,task),value in truth.items():store[f'subset{replication}/{task}/test_y']=value
comparisons=[]
for replication in range(3):
    for candidate in ['scalar','scalar_mean']:
        for control in ['mse','quadratic','potential']:
            left=[r for r in scores if r['replication']==replication and r['task']=='structured' and r['kind']==candidate]
            right=[r for r in scores if r['replication']==replication and r['task']=='structured' and r['kind']==control]
            usable=len(left)==len(right)==3 and all(r['mse'] is not None for r in left+right)
            gain=1-np.mean([r['mse'] for r in left])/np.mean([r['mse'] for r in right]) if usable else None
            directions=[next(r['mse'] for r in left if r['seed']==seed)<next(r['mse'] for r in right if r['seed']==seed) for seed in range(3)] if usable else []
            comparisons.append(dict(replication=replication,candidate=candidate,control=control,mean_reduction=gain,
                seed_directions=directions,descriptive_original_rule=bool(usable and gain>=.05 and all(directions))))
metadata=dict(stage='C3 labeled-subset replication',canonical_commit=CANONICAL_COMMIT,date='2026-10-22',
    source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),dependencies=source_hashes,
    fit_rows=rows,test_scores=scores,comparisons=comparisons,negative_flags=flags,locked_state_sha256=locked,
    locked_prediction_sha256=prediction_hash,lock_metadata=lock,locked_artifact_sha256=lock_hash,
    settings=dict(steps=STEPS,batch=BATCH,learning_rate=.001,optimization_seeds=[0,1,2],labeled_subsets=3,dtype='float32',device='cpu',threads=4,kappa=KAPPA),
    scaling={task:{k:data[k] for k in ['mean','std']} for task,data in tasks.items()},
    protein_training_performed=False,protein_gate_cleared=False,torch=torch.__version__,numpy=np.__version__,
    limitation='Three labeled subsets on the same synthetic function; nested optimizer seeds are not independent data replications. No original gate or protein-advancement decision is changed.')
store['source/python']=np.frombuffer(SOURCE,np.uint8);store['specification/markdown']=np.array(SPEC.decode())
store['metadata/json']=np.array(json.dumps(metadata,allow_nan=False))
with DEST.with_suffix('.npz.tmp').open('xb') as output:np.savez_compressed(output,**store)
DEST.with_suffix('.npz.tmp').replace(DEST)
print('COMPLETE',str(DEST),hashlib.sha256(DEST.read_bytes()).hexdigest(),json.dumps(comparisons),flush=True)
PROGRESS.unlink();LOCK.unlink()
