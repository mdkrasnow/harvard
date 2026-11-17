"""Nine fixed native EqM fits on a high-dimensional finite source (§28).

A complementary controlled regime, not a relabeling of original C2 or a protein
experiment. Reuses the verified canonical core and archived control/oracle code.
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
from scipy.stats import wasserstein_distance
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM,eqm_loss,_models,CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST=HERE/'finite-support.npz';PROGRESS=HERE/'finite-support-progress.npz';LOCK=HERE/'finite-support-locked.npz'
assert not any(p.exists() for p in [DEST,PROGRESS,LOCK]),'Preserve existing evidence.'
SOURCE=Path(__file__).read_bytes()
SPEC=(HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
D,WIDTH,STEPS,BATCH=320,512,5000,256
KINDS=('scalar','vector','dot')
with np.load(HERE/'backbone-rank.npz',allow_pickle=False) as z:
    capacity=json.loads(str(z['metadata/json']));assert capacity['descriptive_scalar_adequacy_by_width']['512']
    capacity_source=z['source/python'].tobytes();control_source=z['dependencies/c1_python'].tobytes()
    assert hashlib.sha256(capacity_source).hexdigest()==capacity['source_sha256']
for source,name in [(control_source,'Control'),(capacity_source,'RankControl')]:
    node=next(n for n in ast.parse(source).body if getattr(n,'name',None)==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_'+name,'exec'))
with np.load(HERE/'c2-results.npz',allow_pickle=False) as z:c2_source=z['source/python'].tobytes()
node=next(n for n in ast.parse(c2_source).body if getattr(n,'name',None)=='NativeModel')
exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_NativeModel','exec'))
helper_source=(HERE.parents[1]/'documentation/Informed Thesis Plan/target_checks.py').read_bytes()
node=next(n for n in ast.parse(helper_source).body if getattr(n,'name',None)=='finite_library_field')
exec(compile(ast.Module(body=[node],type_ignores=[]),'existing_finite_library_field','exec'))

rng=np.random.default_rng(20261401);basis,r=np.linalg.qr(rng.standard_normal((D,2)));basis*=np.sign(np.diag(r))[None,:]
prototypes=(np.array([[-1.5,-.5],[1.5,-.5],[0,1.5]])@basis.T*np.sqrt(D/2)).astype('float32')
library=np.repeat(prototypes,[6,3,1],axis=0);library64=library.astype(float)
store={'source/prototypes':prototypes,'source/library':library,'source/basis':basis,
       'dependencies/c1_python':np.frombuffer(control_source,np.uint8),'dependencies/capacity_python':np.frombuffer(capacity_source,np.uint8),
       'dependencies/c2_python':np.frombuffer(c2_source,np.uint8),'dependencies/target_checks_python':np.frombuffer(helper_source,np.uint8)}


def draw(rng,count):
    ids=rng.integers(10,size=count);gamma=rng.uniform(0,1,(count,1)).astype('float32');noise=rng.standard_normal((count,D)).astype('float32')
    return ids,gamma,noise,gamma*library[ids]+(1-gamma)*noise


def oracle_moments(points,order=256):
    # Squared norms and dot products must share FP64 near a finite support point.
    return finite_library_field(np.asarray(points,dtype=float),library64,order)


def oracle(points):return oracle_moments(points)[0]


def field_batches(model,points):
    with torch.no_grad():return torch.cat([model.field(p.clone()).detach() for p in points.split(512)])


vid,vg,ve,vu=draw(np.random.default_rng(20261402),4096)
begin=time.perf_counter();vfield,vsecond,vnoise=oracle_moments(vu)
coarse=oracle_moments(vu[:512],128)[0]
refinement=float(np.linalg.norm(coarse-vfield[:512])/np.linalg.norm(vfield[:512]));assert refinement<1e-5
assert np.max(abs(oracle(prototypes)))<1e-8
oracle_preparation=time.perf_counter()-begin
validation=torch.from_numpy(vu);vteacher=torch.tensor(vfield,dtype=torch.float64)
store.update({'validation/u':vu,'validation/gamma':vg,'validation/library_ids':vid,'validation/oracle_field':vfield})
print('ORACLE',json.dumps(dict(refinement=refinement,preparation_seconds=oracle_preparation,irreducible_noise=float(vnoise.mean()),field_energy=float(np.mean(vfield**2)))),flush=True)
rows=[];models={}
for seed in range(3):
    torch.manual_seed(seed);reference=ProteinScalarEqM(D,WIDTH);initials={kind:RankControl(reference,kind) for kind in KINDS}
    for kind,model in initials.items():
        for name,value in reference.state_dict().items():
            if kind!='scalar' and name.startswith('energy_head.linear.'):continue
            assert torch.equal(model.core.state_dict()[name],value)
        torch.testing.assert_close(model.field(validation[:4].clone()),torch.zeros(4,D),atol=0,rtol=0)
        probe=copy.deepcopy(model)
        with torch.no_grad():probe.core.energy_head.linear.weight.normal_(0,.02)
        clean=torch.tensor(library[vid[:8]]);g=torch.from_numpy(vg[:8]);e=torch.from_numpy(ve[:8])
        native=eqm_loss(NativeModel(probe),clean,g,e)
        point=g*clean+(1-g)*e;target=4*torch.minimum(torch.ones_like(g),5-5*g)*(clean-e)
        explicit=(probe.field(point.clone(),train=True)-target).square().mean()
        parameters=[p for p in probe.parameters() if p.requires_grad]
        first=torch.autograd.grad(native,parameters,allow_unused=True);second=torch.autograd.grad(explicit,parameters,allow_unused=True)
        torch.testing.assert_close(native,explicit,atol=2e-5,rtol=3e-5)
        for left,right in zip(first,second):
            assert (left is None)==(right is None)
            if left is not None:torch.testing.assert_close(left,right,atol=3e-5,rtol=3e-5)
    for kind in KINDS:
        model=initials[kind];wrapper=NativeModel(model);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        rng=np.random.default_rng(seed);digest=hashlib.sha256();trace=[];finite=True;completed=0;first_gradient=None;begin=time.perf_counter()
        for step in range(1,STEPS+1):
            ids,gamma,noise,_=draw(rng,BATCH)
            for value in [ids,gamma,noise]:digest.update(value.tobytes())
            clean=torch.from_numpy(library[ids]);g=torch.from_numpy(gamma);e=torch.from_numpy(noise)
            optimizer.zero_grad(set_to_none=True);loss=eqm_loss(wrapper,clean,g,e)
            if not torch.isfinite(loss):finite=False;break
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):finite=False;break
            if step==1 or step%250==0:
                norm=float(sum(p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None).sqrt())
                if step==1:first_gradient=norm
            optimizer.step();completed=step
            if step%250==0:
                pred=field_batches(model,validation).double()
                score=float((pred-vteacher).square().sum()/vteacher.square().sum()) if torch.isfinite(pred).all() else None
                trace.append([step,time.perf_counter()-begin,float(loss.detach()),norm,score])
        label=f'seed{seed}/{kind}';row=dict(label=label,seed=seed,kind=kind,finite_updates=finite,completed_updates=completed,
            valid_fit=bool(finite and completed==STEPS),seconds=time.perf_counter()-begin,first_gradient_norm=first_gradient,
            stream_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            cumulative_process_max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
        rows.append(row);models[label]=model
        for name,value in model.state_dict().items():store[label+'/state/'+name]=value.detach().numpy().copy()
        store[label+'/trace_json']=np.array(json.dumps(trace,allow_nan=False))
        payload=dict(store);payload['progress/json']=np.array(json.dumps(dict(rows=rows,phase='fitting'),allow_nan=False));payload['source/python']=np.frombuffer(SOURCE,np.uint8)
        with PROGRESS.with_suffix('.npz.tmp').open('wb') as output:np.savez_compressed(output,**payload)
        PROGRESS.with_suffix('.npz.tmp').replace(PROGRESS);print('FIT',json.dumps(row,allow_nan=False),flush=True)
for seed in range(3):assert len({r['stream_sha256'] for r in rows if r['seed']==seed and r['valid_fit']})<=1
locked=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/state/' in k)).hexdigest()
lock=dict(unix_time=time.time(),fit_count=len(rows),locked_state_sha256=locked,phase='all nine final states locked before test generation')
store['lock/json']=np.array(json.dumps(lock))
with LOCK.open('xb') as output:np.savez_compressed(output,**store)
print('LOCKED',json.dumps(lock),flush=True)

_,tg,_,tu=draw(np.random.default_rng(20261403),32768)
begin=time.perf_counter();teacher,tsecond,tnoise=oracle_moments(tu);test_oracle_seconds=time.perf_counter()-begin
store['test/probe_u']=tu[:512];store['test/oracle_field_probe']=teacher[:512]
starts=np.random.default_rng(20261405).standard_normal((1024,D)).astype('float32');store['sampler/starts']=starts
reference=library[np.random.default_rng(20261406).integers(10,size=1024)];store['sampler/source_reference']=reference
np_rng=np.random.default_rng(20261407);directions=np_rng.standard_normal((128,D));directions/=np.linalg.norm(directions,axis=1)[:,None]
store['sampler/directions']=directions


def sample(field,initial,is_oracle=False):
    state=initial.astype(float if is_oracle else 'float32').copy();valid=np.ones(len(state),bool);begin=time.perf_counter();max_norm=float(np.linalg.norm(state,axis=1).max())
    for _ in range(1000):
        ids=np.flatnonzero(valid)
        if not len(ids):break
        f=field(state[ids]);updated=state[ids]+.01*f
        norms=np.linalg.norm(updated,axis=1);ok=np.isfinite(updated).all(1)&(norms<=100*np.sqrt(D));valid[ids[~ok]]=False;state[ids]=updated
        if np.isfinite(norms).any():max_norm=max(max_norm,float(norms[np.isfinite(norms)].max()))
    return state,valid,time.perf_counter()-begin,max_norm


def summarize(end,valid):
    nearest=np.full(len(end),-1,int);distance=np.linalg.norm(end[valid,None,:]-prototypes[None,:,:],axis=2)
    if valid.any():nearest[valid]=np.argmin(distance,axis=1)
    frequencies=(np.bincount(nearest[valid],minlength=3)/len(end)).tolist()
    value=dict(valid_fraction=float(valid.mean()),component_frequencies=frequencies,
        frequency_l1_from_source=float(np.sum(abs(np.array(frequencies)-np.array([.6,.3,.1])))),
        closest_prototype_coordinate_rmse=float(np.sqrt(np.mean(np.min(distance,axis=1)**2)/D)) if valid.any() else None)
    if valid.any():
        projected=end[valid]@directions.T;target=reference@directions.T
        value['valid_case_sliced_w1']=float(np.mean([wasserstein_distance(projected[:,j],target[:,j]) for j in range(128)]))
    else:value['valid_case_sliced_w1']=None
    return value,nearest


oracle_end,oracle_valid,oracle_sample_seconds,oracle_max_norm=sample(oracle,starts,is_oracle=True)
assert oracle_valid.all()
assert oracle_max_norm<=max(float(np.linalg.norm(starts.astype(float),axis=1).max()),float(np.linalg.norm(prototypes.astype(float),axis=1).max()))+1e-7
oracle_summary,oracle_labels=summarize(oracle_end,oracle_valid)
store['oracle/endpoints']=oracle_end;store['oracle/valid']=oracle_valid
print('ORACLE_SAMPLER',json.dumps(oracle_summary),flush=True)
for row in rows:
    model=models[row['label']];begin=time.perf_counter();pred=field_batches(model,torch.from_numpy(tu)).numpy()
    valid_field=bool(np.isfinite(pred).all())
    error=float(np.sum((pred.astype(float)-teacher)**2)/np.sum(teacher**2)) if valid_field else None
    expected=float(np.mean((pred.astype(float)-teacher)**2)+tnoise.mean()) if valid_field else None
    store[row['label']+'/test_field_probe']=pred[:512]
    result=dict(field_nmse=error,field_finite=valid_field,expected_native_coordinate_mse=expected,test_field_seconds=time.perf_counter()-begin)
    end,valid,seconds,_=sample(lambda point:field_batches(model,torch.tensor(point,dtype=torch.float32)).numpy(),starts)
    summary,labels=summarize(end,valid);common=valid&oracle_valid
    summary.update(seconds=seconds,oracle_assignment_agreement=float(np.mean(common&(labels==oracle_labels))),
        valid_common_endpoint_coordinate_rmse=float(np.sqrt(np.mean((end[common]-oracle_end[common])**2))) if common.any() else None)
    store[row['label']+'/endpoints']=end;store[row['label']+'/valid']=valid
    result['sampler']=summary;row['test']=result
    print('TEST',json.dumps(row,allow_nan=False),flush=True)
adequacy={kind:bool(all(r['valid_fit'] and r['test']['field_nmse'] is not None and r['test']['field_nmse']<=.05 for r in rows if r['kind']==kind)) for kind in KINDS}
metadata=dict(stage='Native high-dimensional finite-support EqM control',date='2026-10-22',canonical_commit=CANONICAL_COMMIT,
    source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),capacity_archive_sha256=hashlib.sha256((HERE/'backbone-rank.npz').read_bytes()).hexdigest(),
    locked_state_sha256=locked,lock_metadata=lock,rows=rows,descriptive_field_adequacy=adequacy,oracle_sampler=oracle_summary,
    oracle_quadrature_refinement=refinement,validation_oracle_preparation_seconds=oracle_preparation,test_oracle_seconds=test_oracle_seconds,oracle_sampler_seconds=oracle_sample_seconds,
    test_irreducible_noise=float(tnoise.mean()),test_oracle_field_energy=float(np.mean(teacher**2)),test_points_sha256=hashlib.sha256(tu.tobytes()).hexdigest(),test_count=len(tu),
    settings=dict(dimension=D,width=WIDTH,steps=STEPS,batch=BATCH,seeds=[0,1,2],learning_rate=.001,dtype='float32',device='cpu',threads=4,oracle_order=256),
    torch=torch.__version__,numpy=np.__version__,protein_training_performed=False,protein_gate_cleared=False,
    limitation='Three prototype locations with empirical multiplicities 6/3/1; no realistic generative generalization, high-dimensional exact gradient projection, or protein prediction claim. All earlier verdicts unchanged.')
store['source/python']=np.frombuffer(SOURCE,np.uint8);store['specification/markdown']=np.array(SPEC.decode());store['metadata/json']=np.array(json.dumps(metadata,allow_nan=False))
with DEST.with_suffix('.npz.tmp').open('xb') as output:np.savez_compressed(output,**store)
DEST.with_suffix('.npz.tmp').replace(DEST)
print('COMPLETE',str(DEST),hashlib.sha256(DEST.read_bytes()).hexdigest(),json.dumps(adequacy),flush=True)
PROGRESS.unlink();LOCK.unlink()
