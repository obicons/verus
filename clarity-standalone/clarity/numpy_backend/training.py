"""Standalone NumPy training using each model's original PPO recipe."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


import numpy as np
from .faithful import FaithfulPPO
from .runtime_adapters import make_adapter,verify_payload,summarize,selection_score,MODEL_INDEX


def save(path,data):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def train(args):
    if args.cpu is not None:os.sched_setaffinity(0,{args.cpu})
    started=time.perf_counter();payload=verify_payload()
    args.output.mkdir(parents=True,exist_ok=False)
    # Formal proof of the shielded model, then pretraining from random weights, then PPO.
    import copy
    from .dispatch import prepare
    stage=dict(start=time.perf_counter())
    # The verify stage's report when the pipeline ran it already; otherwise verify here.
    prepared=getattr(args,'preparation_report',None)
    if prepared is None:
        options=copy.copy(args);options.output=args.output/'preparation'
        prepared=prepare(options)
    elif prepared.get('lookup_manifest_sha256')!=payload:raise ValueError('the verified shield tables differ from the loaded ones')
    stage['preparation']=time.perf_counter()-stage.pop('start');formal_seconds=prepared['formal'].get('seconds',{})
    if not prepared['formal']['verified']:raise RuntimeError('formal verification failed; see '+str(options.output))
    from .initializers import load_initializer
    _t=time.perf_counter()
    engine,metadata,initial_path=load_initializer(args)
    stage['initialization']=time.perf_counter()-_t
    budget=args.episodes
    metadata = dict(metadata, shield_options=args.shield_options)
    adapter=make_adapter(args.model,args.seed,args.schedule_episodes,metadata)
    adapter.controlled_randomness=True
    if metadata.get('model_sha256',metadata.get('model_source_sha256'))!=adapter.model_source_hash:
        raise ValueError('initializer source mismatch')
    if prepared.get('model_sha256')!=adapter.model_source_hash:raise ValueError('verified model source mismatch')
    from clarity.design import training as design_training
    ppo=design_training(args.model)['ppo']   # the model's PPO schedule (design file)
    batch=ppo['episodes_per_update']
    total_updates=(args.schedule_episodes+batch-1)//batch
    checkpoint_count=min(args.checkpoint_count,total_updates+1)
    schedule={k*total_updates//(checkpoint_count-1) for k in range(checkpoint_count)}
    val_cases=ppo['validation_cases']
    initial_parameters={k:v.copy() for k,v in engine.policy.parameters().items()}
    metadata.update(backend='numpy-faithful-original',lookup_manifest_sha256=payload,
                    model_source_sha256=adapter.model_source_hash)
    save(args.output/'protocol.json',dict(model=args.model,seed=args.seed,episodes=budget,
         schedule_episodes=args.schedule_episodes,episodes_per_update=batch,checkpoint_count=checkpoint_count,
         checkpoint_updates=sorted(schedule),validation_cases=val_cases,final_cases=args.eval_episodes,
         settings=engine.settings,optimizer='original Adam',
         value_normalization=ppo['value_normalization'],
         initial_parameters=metadata.get('training_provenance','covered actor initialization'),
         initial_npz_sha256=hashlib.sha256(initial_path.read_bytes()).hexdigest(),
         gaussian_random_numbers='per-episode NumPy streams shared with the controlled original-backend check',
         model_specific_rewards_resets_and_exploration_preserved=True,
         plant='uniform SysML model via the SysML simulator; every model value read from it',
         backend_imports='NumPy only',shield_options=args.shield_options,lookup_manifest_sha256=payload))
    checkpoints=[];best=None;history=[];updates=[];optimizer_seconds=collection_seconds=0.

    def evaluation(policy,split):
        position=adapter.position;state=json.dumps(adapter.rng.bit_generator.state,sort_keys=True)
        adapter.monitor_ns=[]
        _,rows=adapter.collect(policy,val_cases if split=='validation' else args.eval_episodes,
                               training=False,split=split,gamma=engine.gamma)
        assert position==adapter.position and state==json.dumps(adapter.rng.bit_generator.state,sort_keys=True)
        result=summarize(rows);ns=np.asarray(adapter.monitor_ns,dtype=float);adapter.monitor_ns=None
        if len(ns):result.update(monitor_checks=int(len(ns)),monitor_mean_us=float(ns.mean()/1e3),monitor_p99_us=float(np.percentile(ns,99)/1e3))
        return result

    checkpoint_seconds=[0.]
    def checkpoint(episode):
        nonlocal best
        _t=time.perf_counter();result=evaluation(engine,'validation');checkpoint_seconds[0]+=time.perf_counter()-_t
        score=selection_score(result,ppo['selection'])   # the design file's checkpoint ranking
        path=args.output/f'checkpoint-{episode:04d}.npz'
        engine.save(path,dict(metadata,training_episodes=episode))
        record=dict(episode=episode,path=path.name,score=list(score),validation=result)
        checkpoints.append(record)
        if best is None or score>tuple(best['score']):best=record
        save(args.output/'checkpoints.json',dict(checkpoints=checkpoints,selected_episode=best['episode']))
        print('VALIDATION',args.model,args.seed,episode,result['successes'],'/',result['episodes'],flush=True)

    checkpoint(0)
    for update in range((budget+batch-1)//batch):
        count=min(batch,budget-len(history))
        t=time.perf_counter();episodes,rows=adapter.collect(engine,count,training=True,gamma=engine.gamma)
        collection_seconds+=time.perf_counter()-t
        n=len(history)
        for i,row in enumerate(rows):row['episode']=n+i+1
        history.extend(rows)
        with (args.output/'training.jsonl').open('a') as file:
            for row in rows:file.write(json.dumps(row,allow_nan=False)+'\n')
        prepared=engine.prepare_episodes(episodes)
        if engine.minibatch_size is None:orders=[]
        else:
            orders=[np.random.default_rng(np.random.SeedSequence([args.seed,MODEL_INDEX[args.model],update,epoch,1])).permutation(len(prepared.actions))
                    for epoch in range(engine.epochs)]
        lr=ppo['learning_rates'];actor_rate,critic_rate,std_rate=lr['actor'],lr['critic'],lr['std']
        if ppo['learning_rate_schedule']=='linear to zero over the updates':
            decay=(total_updates-(update+1))/max(1,total_updates-1)
            actor_rate,critic_rate,std_rate=actor_rate*decay,critic_rate*decay,std_rate*decay
        elif ppo['learning_rate_schedule']!='constant':raise ValueError('unknown learning-rate schedule')
        rates={k:actor_rate if k.startswith('actor.') else critic_rate if k.startswith('critic.') else std_rate
               for k in engine.policy.parameters()}
        t=time.perf_counter();result=engine.update(prepared,permutations=orders,rates=rates,
                                                  value_normalization=ppo['value_normalization'])
        optimizer_seconds+=time.perf_counter()-t
        updates.append(dict(update=update+1,episode=len(history),optimizer_steps=result['optimizer_steps'],
                            early_stop=result['early_stop'],rates=rates))
        save(args.output/'updates.json',updates)
        save(args.output/'progress.json',dict(episodes=len(history),updates=update+1,
             successes=sum(r['success'] for r in history),unsafe_steps=sum(r['unsafe_steps'] for r in history),
             collection_seconds=collection_seconds,optimizer_seconds=optimizer_seconds,wall_seconds=time.perf_counter()-started))
        print('TRAIN',args.model,args.seed,len(history),'/',budget,'successes',sum(r['success'] for r in rows),'/',count,flush=True)
        if update+1 in schedule:checkpoint(len(history))
    engine.save(args.output/'last.npz',dict(metadata,training_episodes=budget))
    shutil.copyfile(args.output/best['path'],args.output/'best.npz')
    selected,_=FaithfulPPO.load(args.output/'best.npz')
    _t=time.perf_counter();finals={'selected':evaluation(selected,'evaluation')};stage['final_evaluation']=time.perf_counter()-_t
    assert len(history)==budget and (budget!=args.schedule_episodes or len(checkpoints)==checkpoint_count)
    assert verify_payload()==payload
    assert not any(k.split('.')[0] in {'torch','stable_baselines3','gym','gymnasium'} for k in sys.modules)
    report=dict(model=args.model,seed=args.seed,episodes=budget,settings=engine.settings,
                training=summarize(history),updates=updates,checkpoints=checkpoints,
                checkpoint_count=len(checkpoints),selected_episode=best['episode'],evaluations=finals,
                actor_change_l2=float(np.sqrt(sum(np.sum((v-initial_parameters[k]).astype(float)**2) for k,v in engine.policy.parameters().items() if k.startswith('actor.')))),
                backend='numpy',torch_loaded=False,source_and_lookup_unchanged=True,
                collection_seconds=collection_seconds,optimizer_seconds=optimizer_seconds,
                stage_seconds=dict(extract=formal_seconds.get('extract'),verify=formal_seconds.get('verify'),dstl=formal_seconds.get('dstl'),
                                   preparation=stage['preparation'],initialization=stage['initialization'],
                                   ppo_collection=collection_seconds,ppo_optimizer=optimizer_seconds,
                                   checkpoint_evaluation=checkpoint_seconds[0],final_evaluation=stage['final_evaluation']),
                wall_seconds=time.perf_counter()-started)
    save(args.output/'result.json',report)
    if adapter.recorder is not None:adapter.recorder.close()
    print('SELECTED_CHECKPOINT',args.model,args.seed,finals['selected']['successes'],'/',args.eval_episodes,flush=True)
    return report


def evaluate(args):
    payload=verify_payload()
    engine,metadata=FaithfulPPO.load(args.policy)
    if metadata['model']!=args.model:raise ValueError('policy model mismatch')
    metadata=dict(metadata,shield_options=args.shield_options)
    adapter=make_adapter(args.model,args.seed,args.schedule_episodes,metadata)
    if metadata.get('model_sha256',metadata.get('model_source_sha256'))!=adapter.model_source_hash:
        raise ValueError('policy source mismatch')
    adapter.monitor_ns=[]
    _t=time.perf_counter();_,rows=adapter.collect(engine,args.eval_episodes,training=False,split='evaluation',gamma=engine.gamma)
    evaluation_seconds=time.perf_counter()-_t
    if adapter.recorder is not None:adapter.recorder.close()
    summary=summarize(rows);ns=np.asarray(adapter.monitor_ns,dtype=float)
    if len(ns):summary.update(monitor_checks=int(len(ns)),monitor_mean_us=float(ns.mean()/1e3),monitor_p99_us=float(np.percentile(ns,99)/1e3))
    result=dict(model=args.model,seed=args.seed,selected_episode=metadata.get('training_episodes'),
                policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                shield_options=args.shield_options,lookup_manifest_sha256=payload,
                plant='uniform SysML model via the SysML simulator',evaluation=summary,evaluation_seconds=evaluation_seconds)
    if adapter.recorder is None:args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'result.json',result)
    print('SELECTED_CHECKPOINT',args.model,args.seed,result['evaluation']['successes'],'/',args.eval_episodes,flush=True)
    return result
