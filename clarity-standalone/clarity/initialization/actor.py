"""NumPy actor-only supervised initialization with the established coverage gates."""
import math
from pathlib import Path
import numpy as np
from .utils import sha,save
from .data import collect,verify,options


def initialize(policy,model,output,*,seed=42,shield_options=None,dataset=None,epochs=None,
               motor_coordinates='legacy',action_mode=None):
    from clarity.numpy_backend.faithful import NativeAdam
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if epochs is not None and (type(epochs) is not int or epochs<1):raise ValueError('positive initializer epoch count required')
    if action_mode is not None:raise ValueError('current PPO uses the source coolant increment action')
    if dataset is None:
        dataset=output/'data'
        import time as _time;_t=_time.perf_counter()
        collect(model,dataset,shield_options=shield_options,motor_coordinates=motor_coordinates)
        collect_seconds=_time.perf_counter()-_t
    else:collect_seconds=None
    dataset=Path(dataset);coverage=verify(dataset,model)
    if coverage['shield_options']!=options(shield_options):raise ValueError('oracle dataset belongs to a different shield configuration')
    from clarity.methods import of as _method
    method=_method(model)
    if method=='centred' and coverage['motor_coordinates']!=motor_coordinates:raise ValueError('motor oracle observation coordinates mismatch')
    data={}
    for split in ('train','validation'):
        with np.load(dataset/(split+'.npz'),allow_pickle=False) as a:
            data[split]={k:a[k].astype(np.float32) for k in ('observations','actions','raw')}
    params={k:v for k,v in policy.parameters().items() if k.startswith('actor.')}
    untouched={k:v.copy() for k,v in policy.parameters().items() if k not in params}
    optimizer=NativeAdam(params,epsilon=1e-8)
    from clarity.design import training as design_training
    pre=design_training(model)['pretraining']   # epochs, learning rate, batch, seed offset (design file)
    epochs=epochs or pre['epochs']
    # The action ranges from the SysML: with a slew limit (exp-inverse method) the input limits and
    # change per step; for the offset and concave methods the actuator bounds (centre and half-width).
    if method=='exp-inverse':
        from clarity.cstr.model import ReactorModel
        limits=ReactorModel().limits
        coolant_lo,coolant_hi,coolant_step=limits.input[0],limits.input[1],limits.slew
    if method in ('offset','concave'):
        from clarity.prepared_devices.models import DeviceModel
        from clarity.design import folder
        action_lo,action_hi=DeviceModel(folder(model)).action_bounds
        action_mid,action_half=(action_lo+action_hi)/2,(action_hi-action_lo)/2
    rng=np.random.default_rng(seed+pre['seed_offset'])

    def prediction(batch):
        obs=batch['observations']
        critic=np.zeros((len(obs),policy.spec['critic_obs_dim']),np.float32)
        mean,_,_,cache=policy.forward(obs,critic,cache=True)
        derivative=np.ones_like(mean)
        if method=='exp-inverse':
            unbounded=batch['raw'][:,2:3]+coolant_step*np.tanh(mean)
            predicted=np.clip(unbounded,coolant_lo,coolant_hi)
            derivative=coolant_step*(1-np.tanh(mean)**2)*((unbounded>=coolant_lo)&(unbounded<=coolant_hi))
        elif method in ('offset','concave'):
            predicted=action_mid+action_half*np.tanh(mean);derivative=action_half*(1-np.tanh(mean)**2)
        else:predicted=mean
        return predicted,derivative,cache

    def metrics(batch):
        error=np.abs(prediction(batch)[0]-batch['actions']).ravel()
        return dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(error)),
                    p95_absolute_error=float(np.quantile(error,.95)),max_absolute_error=float(error.max()))

    initial=metrics(data['validation']);best=None;history=[]
    for epoch in range(1,epochs+1):
        rate=pre['learning_rate'] if pre['learning_rate_schedule']=='constant' else pre['learning_rate']*(.1+.9*(1-epoch/epochs))
        order=rng.permutation(len(data['train']['actions']))
        for start in range(0,len(order),pre['batch']):
            batch={k:v[order[start:start+pre['batch']]] for k,v in data['train'].items()}
            predicted,derivative,cache=prediction(batch)
            scale=action_half if method in ('offset','concave') else 1.
            dmean=2*(predicted-batch['actions'])*derivative/(len(predicted)*scale**2)
            gradients=policy.backward(dmean,np.zeros_like(policy.log_std),np.zeros(len(predicted),np.float32),cache)
            gradients={k:gradients[k] for k in params}
            norm=np.linalg.norm(np.asarray([np.linalg.norm(g.ravel()) for g in gradients.values()],np.float32))
            factor=min(1.,1./(float(norm)+1e-6))
            optimizer.step(params,{k:g*factor for k,g in gradients.items()},{k:rate for k in params})
        if epoch%10==0 or epoch==epochs:
            validation=metrics(data['validation']);history.append(dict(epoch=epoch,validation=validation))
            if not math.isfinite(validation['rmse']):raise RuntimeError('nonfinite oracle loss')
            if best is None or validation['rmse']<best[0]:
                best=(validation['rmse'],epoch,{k:v.copy() for k,v in params.items()})
    for k,v in best[2].items():params[k][...]=v
    if not all(np.array_equal(policy.parameters()[k],v) for k,v in untouched.items()):
        raise RuntimeError('oracle changed critic or variance parameters')
    report=dict(schema='clarity.coverage-actor-initialization.numpy.v1',model=model,seed=seed,
                coverage_sha256=sha(dataset/'coverage.json'),coverage_passed=coverage['coverage_passed'],
                epochs=epochs,selected_epoch=best[1],initial=initial,selected=metrics(data['validation']),history=history,
                critic_and_variance_parameters_unchanged=True,optimizer_imported_into_rl=False,
                backend='NumPy',fitter_sha256=sha(Path(__file__)))
    report['collect_seconds']=collect_seconds
    save(output/'initialization.json',report)
    return report
