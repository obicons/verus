"""Generate, bind and verify the same coverage protocol for every continuous policy."""
import json,inspect
from pathlib import Path
import numpy as np
from .utils import sha,save
from . import collectors as c

def options(values):
    result={k:str(v) if isinstance(v,Path) else v for k,v in (values or {}).items()
        if v is not None and not (k in ('perturbations','perturbation_mode') and v=='none')
        and not (k=='kick_amperes' and v==.1) and not (k=='preflight_repair' and v is True)}
    result.pop('temperature_kick_bound_kelvin',None)
    return result

def shield_binding(model,values):
    values=options(values)
    from clarity.methods import of as _method
    from clarity.design import folder
    method=_method(model)
    if method=='free-coordinate':
        from clarity.pendulum.shield_factory import make_pendulum_shield
        shield=make_pendulum_shield(c.PENDULUM,**values)
    elif method=='centred':
        from clarity.dc_motor.model import MotorModel
        from clarity.dc_motor.shield_factory import make_motor_shield
        shield=make_motor_shield(MotorModel(),**values)
    elif method=='exp-inverse':
        from clarity.taylor_lookup.adapters import FirstOrderReactor
        token=c.OPTIONS.set(values)
        try:shield=FirstOrderReactor(c.reactor_model())
        finally:c.OPTIONS.reset(token)
    else:
        from clarity.prepared_devices.shield import make_device_shield
        shield=make_device_shield(folder(model),**values)
    report=shield.report() if hasattr(shield,'report') else getattr(shield,'certificate',{})
    digests={}
    def visit(value,prefix=''):
        if isinstance(value,dict):
            for key,item in value.items():visit(item,prefix+'/'+key)
        elif isinstance(value,str) and len(value)==64 and all(ch in '0123456789abcdef' for ch in value):digests[prefix]=value
    visit(report)
    if hasattr(shield,'lib') and hasattr(shield.lib,'device_certificate_hash'):digests['device_certificate']=shield.lib.device_certificate_hash().decode()
    if hasattr(shield,'prediction'):visit(shield.prediction.report,'/prediction')
    return dict(type=type(shield).__module__+'.'+type(shield).__qualname__,
        implementation_sha256=sha(Path(inspect.getfile(type(shield)))),digests=digests)

def collect(model,directory,*,shield_options=None,motor_coordinates='source'):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    shield_options=options(shield_options)
    reports={};token=c.OPTIONS.set(shield_options)
    try:
        from clarity.design import training as design_training
        pre=design_training(model)['pretraining']   # data seeds and coverage quota (design file)
        for split,seed in [('train',pre['data_seeds']['train']),('validation',pre['data_seeds']['validation'])]:
            from clarity.methods import of as _method
            from clarity.design import folder
            method=_method(model)
            if method=='free-coordinate':result=c.collect_pendulum(split,seed)
            elif method=='exp-inverse':result=c.collect_reactor(split,seed)
            elif method=='centred':result=c.collect_motor(split,seed)
            else:result=c.collect_device(folder(model),split,seed)
            store,counts,rows,expected=result
            minimum=pre['minimum_stratum_examples']
            missing=[k for k in expected if counts[k]<minimum]
            if missing:raise RuntimeError('oracle coverage quota failed: '+repr(missing))
            observations=np.asarray([x[0] for x in store],np.float32)
            if method=='centred' and motor_coordinates=='source':
                from clarity.dc_motor.model import MotorModel
                m=MotorModel();observations=np.asarray([m.observation(x[2][:2],x[2][4],x[2][2]) for x in store],np.float32)
            arrays=dict(observations=observations,actions=np.asarray([x[1] for x in store],np.float32)[:,None],
                raw=np.asarray([x[2] for x in store],np.float64),trajectory=np.asarray([x[3] for x in store],np.int32),
                strata=np.asarray([x[4] for x in store]),stages=np.asarray([x[5] for x in store],np.int8))
            np.savez_compressed(directory/(split+'.npz'),**arrays)
            reports[split]=dict(seed=seed,examples=len(store),required_strata=len(expected),quota_minimum=minimum,
                minimum_stratum_occupancy=min(counts[k] for k in expected),missing_strata=missing,counts=dict(sorted(counts.items())),
                observations=c.coverage_array(arrays['raw']),actions=c.coverage_array(arrays['actions']),
                trajectories_summary=rows,dataset_sha256=sha(directory/(split+'.npz')))
        train=np.load(directory/'train.npz');valid=np.load(directory/'validation.npz')
        tr={tuple(x) for x in np.column_stack((train['raw'],train['actions']))}
        overlap=sum(tuple(x) in tr for x in np.column_stack((valid['raw'],valid['actions'])))
        if overlap:raise RuntimeError('oracle training/validation split overlaps')
        from clarity.paths import ROOT
        report=dict(schema='clarity.oracle-coverage.v1',model=model,model_source_sha256=sha(_model_file(model)),
            shield_options=shield_options,
            motor_coordinates=motor_coordinates,coverage_passed=True,splits=reports,exact_repeated_physical_rows=0,
            split_unit='whole trajectory or independent state probe',collector_sha256=sha(Path(c.__file__)),
            shield_binding=shield_binding(model,shield_options))
        save(directory/'coverage.json',report)
        return report
    finally:c.OPTIONS.reset(token)

def _model_file(model):
    """The uniform SysML model the oracle data was collected from."""
    from clarity.uniform_model import model_path
    from clarity.design import folder
    return model_path(folder(model))


def verify(directory,model):
    directory=Path(directory);report=json.loads((directory/'coverage.json').read_text())
    if not report['coverage_passed'] or report['exact_repeated_physical_rows'] or report['model']!=model:raise ValueError('oracle coverage/split gate failed')
    from clarity.paths import ROOT
    if report['model_source_sha256']!=sha(_model_file(model)):raise ValueError('oracle plant source changed')
    if report.get('shield_binding')!=shield_binding(model,report['shield_options']):raise ValueError('oracle shield certificate/runtime binding changed')
    for split in ('train','validation'):
        row=report['splits'][split]
        if row['missing_strata'] or row['minimum_stratum_occupancy']<row['quota_minimum']:raise ValueError('oracle quota failed')
        if sha(directory/(split+'.npz'))!=row['dataset_sha256']:raise ValueError('oracle dataset changed')
    return report
