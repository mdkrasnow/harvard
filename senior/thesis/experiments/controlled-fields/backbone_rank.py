"""Fixed 18-fit full-rank field diagnostic, specification section 25.

Known field regression, not native generative EqM or a protein experiment.
Canonical scalar core and archived C1 control methods are reused unchanged.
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
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'models'))
from scalar_eqm import ProteinScalarEqM,_models,CANONICAL_COMMIT

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
DEST=HERE/'backbone-rank.npz';PROGRESS=HERE/'backbone-rank-progress.npz';LOCK=HERE/'backbone-rank-locked.npz'
assert not any(p.exists() for p in [DEST,PROGRESS,LOCK]),'Preserve prior diagnostic evidence.'
SOURCE=Path(__file__).read_bytes()
SPEC=(HERE.parents[1]/'documentation/Informed Thesis Plan/experimental-specification.md').read_bytes()
D,STEPS,BATCH=320,5000,256
KINDS=('scalar','vector','dot')
with np.load(HERE/'c1-results.npz',allow_pickle=False) as z:
    c1_source=z['source/python'].tobytes();m=json.loads(str(z['metadata/json']))
    assert hashlib.sha256(c1_source).hexdigest()==m['source_sha256']
node=next(n for n in ast.parse(c1_source).body if getattr(n,'name',None)=='Control')
exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_C1_Control','exec'))


class RankControl(Control):
    def __init__(self,reference,kind):
        nn.Module.__init__(self);self.core,self.kind=copy.deepcopy(reference),kind
        if kind!='scalar':
            self.core.energy_head.linear=nn.Linear(reference.energy_head.linear.in_features,D)
            nn.init.zeros_(self.core.energy_head.linear.weight);nn.init.zeros_(self.core.energy_head.linear.bias)


def draw(rng,count):
    sigma=rng.uniform(.05,2,(count,1)).astype('float32')
    return sigma*rng.standard_normal((count,D)).astype('float32')


def prediction(model,points):
    with torch.no_grad():return torch.cat([model.field(chunk.clone()).detach() for chunk in points.split(512)])


validation_np=draw(np.random.default_rng(20261301),4096);validation=torch.from_numpy(validation_np)
store={'validation/x':validation_np,'dependencies/c1_python':np.frombuffer(c1_source,np.uint8)}
rows=[];models={}
for width in [128,512]:
    for seed in range(3):
        torch.manual_seed(seed);reference=ProteinScalarEqM(D,width)
        initials={kind:RankControl(reference,kind) for kind in KINDS}
        for kind,model in initials.items():
            for name,value in reference.state_dict().items():
                if kind!='scalar' and name.startswith('energy_head.linear.'):continue
                assert torch.equal(model.core.state_dict()[name],value),(width,seed,kind,name)
            torch.testing.assert_close(model.field(validation[:4].clone()),torch.zeros(4,D),atol=0,rtol=0)
        for kind in ['scalar','dot']:
            probe=copy.deepcopy(initials[kind])
            with torch.no_grad():probe.core.energy_head.linear.weight.normal_(0,.02)
            point=validation[:4].clone().requires_grad_(True)
            manual=-torch.autograd.grad(probe.energy(point).sum(),point,create_graph=True)[0]
            torch.testing.assert_close(manual,probe.field(validation[:4].clone(),train=True),atol=2e-5,rtol=2e-5)
        for kind in KINDS:
            model=initials[kind];optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            rng=np.random.default_rng(seed);digest=hashlib.sha256();trace=[];finite=True;completed=0
            begin=time.perf_counter();validation_seconds=0.
            for step in range(1,STEPS+1):
                array=draw(rng,BATCH);digest.update(array.tobytes());x=torch.from_numpy(array)
                optimizer.zero_grad(set_to_none=True)
                field=model.field(x.clone(),train=True);loss=(field+x).square().mean()
                if not torch.isfinite(loss):finite=False;break
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):finite=False;break
                if step==1 or step%250==0:
                    norm=float(sum(p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None).sqrt())
                    if step==1:first_gradient=norm
                optimizer.step();completed=step
                if step%250==0:
                    t=time.perf_counter();pred=prediction(model,validation)
                    score=float((pred.double()+validation.double()).square().sum()/validation.double().square().sum()) if torch.isfinite(pred).all() else None
                    validation_seconds+=time.perf_counter()-t
                    trace.append([step,time.perf_counter()-begin,float(loss.detach()),norm,score])
            seconds=time.perf_counter()-begin;label=f'width{width}/seed{seed}/{kind}'
            row=dict(label=label,width=width,seed=seed,kind=kind,finite_updates=finite,completed_updates=completed,
                valid_fit=bool(finite and completed==STEPS),seconds=seconds,validation_seconds=validation_seconds,
                first_gradient_norm=first_gradient,stream_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                cumulative_process_max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
            rows.append(row);models[label]=model
            for name,value in model.state_dict().items():store[label+'/state/'+name]=value.detach().numpy().copy()
            store[label+'/trace_json']=np.array(json.dumps(trace,allow_nan=False))
            payload=dict(store);payload['progress/json']=np.array(json.dumps(dict(rows=rows,phase='fitting'),allow_nan=False));payload['source/python']=np.frombuffer(SOURCE,np.uint8)
            temporary=PROGRESS.with_suffix('.npz.tmp')
            with temporary.open('wb') as output:np.savez_compressed(output,**payload)
            temporary.replace(PROGRESS);print('FIT',json.dumps(row,allow_nan=False),flush=True)
for seed in range(3):assert len({r['stream_sha256'] for r in rows if r['seed']==seed and r['valid_fit']})<=1
locked=hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(store.items()) if '/state/' in k)).hexdigest()
lock=dict(unix_time=time.time(),fit_count=len(rows),locked_state_sha256=locked,phase='all final states locked before test draws')
store['lock/json']=np.array(json.dumps(lock,allow_nan=False))
with LOCK.open('xb') as output:np.savez_compressed(output,**store)
print('LOCKED',json.dumps(lock),flush=True)

# No final test inputs or sampler starts exist before the final states above lock.
test_np=draw(np.random.default_rng(20261302),32768);test=torch.from_numpy(test_np)
starts=np.random.default_rng(20261303).standard_normal((1024,D)).astype('float32')
store['test/probe_x']=test_np[:512];store['sampler/starts']=starts
teacher_energy=.5*(test_np.astype(float)**2).sum(1)
for row in rows:
    model=models[row['label']];label=row['label'];t=time.perf_counter()
    field=prediction(model,test).numpy();valid_field=bool(np.isfinite(field).all())
    error=float(np.sum((field.astype(float)+test_np)**2)/np.sum(test_np.astype(float)**2)) if valid_field else None
    result=dict(field_nmse=error,field_finite=valid_field,test_seconds=time.perf_counter()-t)
    store[label+'/test_field_probe']=field[:512]
    if row['kind']!='vector':
        with torch.no_grad():
            origin=float(model.energy(torch.zeros(1,D))[0]);energy=np.concatenate([model.energy(chunk).detach().numpy() for chunk in test.split(512)])-origin
        result['gauge_energy_normalized_rmse']=float(np.sqrt(np.mean((energy.astype(float)-teacher_energy)**2))/teacher_energy.std()) if np.isfinite(energy).all() else None
    basis=None
    if row['kind']=='scalar':
        W=model.core.x_embedder[0].weight.detach().numpy().astype(float)
        _,s,Vh=np.linalg.svd(W,full_matrices=False);rank=int(np.sum(s>s[0]*max(W.shape)*np.finfo(float).eps));basis=Vh[:rank]
        null=test_np.astype(float)-(test_np@basis.T)@basis
        floor=float(np.sum(null**2)/np.sum(test_np.astype(float)**2))
        result.update(first_layer_rank=rank,nullity=D-rank,finite_test_rowspace_floor=floor)
        if error is not None:assert error>=floor-1e-6
    state=torch.from_numpy(starts.copy());valid=np.ones(len(starts),bool);increases=0;updates=0
    initial_energy=.5*np.sum(starts.astype(float)**2,1);begin=time.perf_counter()
    for step in range(1000):
        ids=np.flatnonzero(valid)
        if not len(ids):break
        before=state[ids].clone();f=prediction(model,before);after=before+.05*f
        ok=torch.isfinite(after).all(1).numpy()&(torch.linalg.vector_norm(after,dim=1).numpy()<=100*np.sqrt(D))
        valid[ids[~ok]]=False
        increases+=int((after.double().square().sum(1)>before.double().square().sum(1)+1e-10).sum());updates+=len(ids)
        state[ids]=after
    end=state.numpy();store[label+'/sampler_endpoints']=end;store[label+'/sampler_valid']=valid
    sampler=dict(valid_fraction=float(valid.mean()),seconds=time.perf_counter()-begin,
        finite_case_coordinate_rms=float(np.sqrt(np.mean(end[valid].astype(float)**2))) if valid.any() else None,
        all_path_coordinate_rms=float(np.sqrt(np.mean(end.astype(float)**2))) if valid.all() else None,
        true_energy_increase_step_fraction=increases/updates if updates else None,
        valid_mean_true_energy_change=float(np.mean(.5*np.sum(end[valid].astype(float)**2,1)-initial_energy[valid])) if valid.any() else None)
    if basis is not None and result['nullity']>0 and valid.any():
        initial_null=starts[valid].astype(float)-(starts[valid]@basis.T)@basis
        final_null=end[valid].astype(float)-(end[valid]@basis.T)@basis
        sampler['null_component_coordinate_rms_drift']=float(np.sqrt(np.mean((final_null-initial_null)**2)))
    result['sampler']=sampler;row['test']=result
    print('TEST',json.dumps(row,allow_nan=False),flush=True)
checks={str(width):bool(all(r['valid_fit'] and r['test']['field_nmse'] is not None and r['test']['field_nmse']<=.05 for r in rows if r['width']==width and r['kind']=='scalar')) for width in [128,512]}
metadata=dict(stage='Known full-rank field backbone capacity diagnostic',date='2026-10-22',canonical_commit=CANONICAL_COMMIT,
    source_sha256=hashlib.sha256(SOURCE).hexdigest(),specification_sha256=hashlib.sha256(SPEC).hexdigest(),c1_source_sha256=hashlib.sha256(c1_source).hexdigest(),
    locked_state_sha256=locked,lock_metadata=lock,rows=rows,descriptive_scalar_adequacy_by_width=checks,
    settings=dict(dimension=D,widths=[128,512],seeds=[0,1,2],steps=STEPS,batch=BATCH,learning_rate=.001,device='cpu',dtype='float32',threads=4),
    test_point_count=len(test_np),test_points_sha256=hashlib.sha256(test_np.tobytes()).hexdigest(),full_test_points_stored=False,
    test_regeneration='draw(default_rng(20261302),32768); helper/source embedded',torch=torch.__version__,numpy=np.__version__,
    protein_training_performed=False,protein_gate_cleared=False,
    limitation='Known isotropic full-rank field, not native transport or protein prediction. Width changes capacity and cost as well as rank. No completed gate is replaced; peak process RSS is cumulative.')
store['source/python']=np.frombuffer(SOURCE,np.uint8);store['specification/markdown']=np.array(SPEC.decode());store['metadata/json']=np.array(json.dumps(metadata,allow_nan=False))
with DEST.with_suffix('.npz.tmp').open('xb') as output:np.savez_compressed(output,**store)
DEST.with_suffix('.npz.tmp').replace(DEST)
print('COMPLETE',str(DEST),hashlib.sha256(DEST.read_bytes()).hexdigest(),json.dumps(checks),flush=True)
PROGRESS.unlink();LOCK.unlink()
