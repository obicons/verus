"""CLARITY: controllers from SysML v2 models. This command does single runs (--mode). The whole
pipeline runs as stages: pipeline.py --stages GROUP --output DIR (pipeline.py --stages all --help
shows their options, --list-stages lists them); pipeline.py --check checks the installation."""
import argparse
import os
from pathlib import Path
import sys
from .paths import ROOT
from .numpy_backend.dispatch import pipeline_names

MODELS=pipeline_names()   # the continuous models found under sysml-models/uniform, by command-line name

DISCRETE=('thermostat','cruise','mixing')


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',choices=[*MODELS,*DISCRETE,'all'],default='all',help='the model (all: the five continuous models for train and prepare, the three discrete models for analytic)')
    p.add_argument('--mode',choices=['train','evaluate','prepare','analytic'],required=True,help='train: verification, pretraining, PPO training and evaluation; evaluate: a saved controller; prepare: verification only; analytic: a discrete model\'s controller')
    p.add_argument('--output',type=Path,required=True,help='a new output folder')
    p.add_argument('--seed',type=int,default=45,help='the training seed')
    p.add_argument('--episodes',type=int,default=500,help='PPO training episodes')
    p.add_argument('--schedule-episodes',type=int,default=500,help='the training length the checkpoint and learning-rate schedules are planned for (keep 500 to run a shorter prefix of the full schedule)')
    p.add_argument('--checkpoint-count',type=int,default=30,help='checkpoints saved for selection, the pretrained network included (at most one per PPO update)')
    p.add_argument('--eval-episodes',type=int,default=100,help='final-evaluation episodes')
    p.add_argument('--policy',type=Path,help='the controller to evaluate (a saved .npz checkpoint)')
    p.add_argument('--initializer',type=Path,help='a pretrained network to start PPO from, in place of pretraining (it must have been pretrained on this SysML model)')
    p.add_argument('--initialization-data',type=Path,help='pretraining data to use in place of collecting it from the teacher')
    p.add_argument('--initialization-epochs',type=int,help='pretraining epochs (default: the design file)')
    p.add_argument('--shield-backend',choices=['taylor-lookup'],default=None,help=argparse.SUPPRESS)
    p.add_argument('--nuxmv',type=Path,default=ROOT/'tools/nuxmv/bin/nuXmv',help='the nuXmv executable')
    p.add_argument('--timeout',type=int,default=300,help='seconds per nuXmv proof')
    p.add_argument('--cpu',type=int,help='run on this CPU core only')
    p.add_argument('--max-steps',type=int,default=1200,help='the episode length of a discrete model\'s evaluation')
    p.add_argument('--regenerate-tables',action='store_true',help='rebuild the shield tables even when the present ones are current')
    return p


# The stage groups. Each runs the groups before it, so each is one end-to-end command:
#   base     SysML -> nuXmv verification -> DSTL companion -> shield tables -> pretraining -> PPO -> evaluation
#   case-b   base, then the KF/EKF synthesis, radii, certificates, honest runs and their record
#   all      case-b, then the base-pipeline tables and the results document
# Attack batteries are opt-in (--batteries): without it the attack stages are left out.
STEPS={'base':('tables','verify','pretrain-data','pretrain','train','evaluate'),
       'case-b':('controllers','kf-synthesis','start-error','radius','certificate','honest','attack-spec','attacks','record'),
       'results':('paper-tables','results','record-results')}
GROUPS={'base':STEPS['base'],'case-b':STEPS['base']+STEPS['case-b'],'all':STEPS['base']+STEPS['case-b']+STEPS['results'],
        'results':STEPS['results']}
ATTACK_STAGES=('attack-spec','battery','attacks')


def stage_parser():
    p=argparse.ArgumentParser(prog='pipeline.py --stages',description='Run pipeline stages alone or in sequence, reusing saved files '
        '(clarity/stages/__init__.py). Groups, each running the ones before it: base (through training and evaluation), '
        'case-b (through the certificates and honest runs), all (through the results document); results: the results stages alone. '
        'Attack batteries only with --batteries.')
    p.add_argument('--stages',help='comma list of stages or groups (base, case-b, all, results); --list-stages shows them')
    p.add_argument('--dry-run',action='store_true',help='print the stages the command would run, in order, with their saved state, and run none')
    p.add_argument('--list-stages',action='store_true',help='list the stages of each model and whether their files are saved')
    p.add_argument('--model',default='all',help='continuous models by command-line name (comma list: '+', '.join(MODELS)+'), or all')
    p.add_argument('--output',type=Path,required=True,help='the run folder; each model and stage gets its own folder in it')
    p.add_argument('--regenerate',nargs='?',const='all',help='rerun every needed stage, or the named stages (comma list) and the stages after them')
    p.add_argument('--seed',type=int,default=45,help='the training seed (default of --seeds), and the seed whose controllers the certificates\' evidence runs use')
    p.add_argument('--seeds',help='training seeds (comma list; default --seed): the seeded stages (pretrain, train, evaluate) run for each, '
        'and the Case B and results stages use the controllers of each')
    p.add_argument('--episodes',type=int,default=500,help='PPO training episodes')
    p.add_argument('--schedule-episodes',type=int,default=500,help='the training length the checkpoint and learning-rate schedules are planned for (keep 500 to run a shorter prefix of the full schedule)')
    p.add_argument('--checkpoint-count',type=int,default=30,help='checkpoints saved for selection, the pretrained network included (at most one per PPO update)')
    p.add_argument('--eval-episodes',type=int,default=100,help='final-evaluation episodes')
    p.add_argument('--initialization-epochs',type=int,help='pretraining epochs (default: the design file)')
    p.add_argument('--shield-backend',choices=['taylor-lookup'],default='taylor-lookup',help=argparse.SUPPRESS)
    p.add_argument('--nuxmv',type=Path,default=ROOT/'tools/nuxmv/bin/nuXmv',help='the nuXmv executable')
    p.add_argument('--timeout',type=int,default=300,help='seconds per nuXmv proof')
    p.add_argument('--cpu',type=int,help='run on this CPU core only')
    p.add_argument('--workers',default='1',help='worker processes of every stage (default 1: one core; auto: every core); the results do not depend on it')
    p.add_argument('--policies',help='controllers given in place of the trained ones: MODEL=DIR (comma list)')
    p.add_argument('--batteries',default='none',help='attack runs, opt-in (default none: no attack stages; the pipeline ends with the certificates, honest runs and results): '
        'all or bounds (every model\'s hidden-attack upper bounds and the tests of the bound programs, case-b/attacks/run_attacks.py); tau-sweep (the rotary pendulum threshold sweep\'s lower bounds) only when named, e.g. all,tau-sweep; '
        'settings: attack-spec.json (bounds, sweeps), changed with --attack-set')
    p.add_argument('--attack-starts',type=int,help=argparse.SUPPRESS)
    p.add_argument('--attack-limit',type=int,default=0,help=argparse.SUPPRESS)
    p.add_argument('--attack-settings',type=Path,help='another attacker settings file (default: case-b/attacks/attack-spec.json)')
    p.add_argument('--attack-set',action='append',default=[],metavar='KEY=VALUE',help='override one attacker setting: a dotted key into the settings, a JSON value (repeatable)')
    p.add_argument('--default-start-only',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--battery-shards',type=int,default=0,metavar='CPUS',help=argparse.SUPPRESS)
    p.add_argument('--in-process',action='store_true',help='run every stage in this process (default: each stage in its own process, timed)')
    p.add_argument('--list-batteries',action='store_true',help='print each model\'s attack runs (stages battery@<run>: CPUs, needs) as JSON lines')
    return p


def base_argv(argv):
    """The command line without the stage selection (for one stage's own process)."""
    out=[];skip=False
    for i,a in enumerate(argv):
        if skip:skip=False;continue
        name=a.split('=',1)[0]
        if name in ('--stages','--model','--regenerate','--seed'):
            if '=' not in a and not (name=='--regenerate' and (i+1>=len(argv) or argv[i+1].startswith('--'))):skip=True
            continue
        if name in ('--list-stages','--list-batteries','--in-process','--dry-run'):continue
        out.append(a)
    return out


def stages_main(argv):
    import json
    from clarity import stages
    from clarity.stages import base,case_b,results  # registers the stages
    p=stage_parser();args=p.parse_args(argv)
    from . import workers
    try:
        args.workers=workers.parse(args.workers)
    except ValueError:
        p.error('--workers: a positive count or auto')
    os.environ['CLARITY_WORKERS']=str(args.workers)   # every stage and program it runs
    args.regenerate_tables='tables' in (args.regenerate or '').split(',')   # only when named
    names=[m.strip() for m in args.model.split(',')] if args.model!='all' else list(MODELS)
    from .design import folder
    try:models=[folder(n) for n in names]
    except ValueError as e:p.error(str(e))
    runs=args.output.resolve();ctx=stages.Context('shared',runs,args)
    args.models=models;args.base_argv=None if args.in_process else base_argv(argv)+['--seed',str(args.seed)]
    if args.list_stages:
        for m in models:
            print(m+' ('+case_b.kind(m)+')')
            for name,state,about in stages.status(ctx,m):print(f'  {name:14s} {state:8s} {about}')
        return 0
    if args.list_batteries:   # the runs a scheduler can place on their own cores (stage battery@<run>)
        if args.batteries=='none':p.error('--list-batteries: the attack batteries are opt-in; name them with --batteries (e.g. --batteries all)')
        args.part=None
        for m in models:
            c=stages.Context(m,runs,args)
            for name,(cpus,need) in case_b.battery_runs(c).items():
                print(json.dumps(dict(model=c.pipeline_name,stage='battery@'+name,cpus=cpus,needs=['battery@'+n for n in need])))
        return 0
    if not args.stages:p.error('--stages or --list-stages required')
    requested=[]
    for m in models:
        c=stages.Context(m,runs,args)
        for item in args.stages.split(','):
            for name in GROUPS.get(item,(item,)):
                base,seed=stages.split(name)
                if base not in stages.REGISTRY:p.error('unknown stage: '+name)
                if base in ATTACK_STAGES and args.batteries=='none':
                    if item in GROUPS:continue
                    p.error(f'{name}: the attack batteries are opt-in; name them with --batteries (e.g. --batteries all)')
                if item in GROUPS and not stages.REGISTRY[name].applies(c):continue
                if stages.REGISTRY[base].seeded and seed is None:   # one per training seed
                    requested+=[(m,f'{base}@{s}') for s in case_b.seeds(c) if (m,f'{base}@{s}') not in requested]
                elif (m,name) not in requested:
                    requested.append((m,name))
    regenerate=None if args.regenerate is None else ('all' if args.regenerate=='all' else set(args.regenerate.split(',')))
    if args.dry_run:
        try:
            plan=stages.plan(ctx,requested)
        except stages.StageError as e:
            print('STAGE ERROR:',e,file=sys.stderr);return 1
        for m,n,state in plan:print(f'{m+"/"+n:34s} {state}')
        return 0
    try:
        done=stages.execute(ctx,requested,regenerate)
    except stages.StageError as e:
        print('STAGE ERROR:',e,file=sys.stderr);return 1
    for (m,n),folder in done.items():
        if (m,n) in [stages.normalize(a,b,ctx) for a,b in requested]:print(f'{m}/{n}: {folder}')
    return 0


def main(argv=None):
    argv=sys.argv[1:] if argv is None else list(argv)
    if '--stages' in argv or '--list-stages' in argv or '--list-batteries' in argv or any(a.startswith('--stages=') for a in argv):
        return stages_main(argv)
    if argv==['--check']:
        from .runtime import check_environment
        return check_environment()
    p=parser();args=p.parse_args(argv)
    if min(args.episodes,args.schedule_episodes,args.eval_episodes,args.timeout,args.max_steps)<=0:p.error('budgets must be positive')
    if args.checkpoint_count<2:p.error('checkpoint count must be at least two')
    if args.episodes>args.schedule_episodes:p.error('episodes exceed schedule-episodes')
    if args.seed<0:p.error('seed must be nonnegative')
    if args.initialization_epochs is not None and args.initialization_epochs<1:p.error('initialization-epochs must be positive')
    if args.mode=='analytic':
        if args.model not in (*DISCRETE,'all'):p.error('analytic requires a discrete model')
        from .discrete.pipeline import main as discrete
        return discrete(['--model',args.model,'--mode','analytic','--output',str(args.output),
                         '--nuxmv',str(args.nuxmv),'--timeout',str(args.timeout),'--seed',str(args.seed),
                         '--max-steps',str(args.max_steps),'--test-episodes',str(args.eval_episodes)])
    if args.model in DISCRETE:p.error('the discrete models run only in --mode analytic')
    if args.mode=='evaluate' and (args.policy is None or args.model=='all'):p.error('evaluation requires one model and --policy')
    saved_shield={}
    if args.mode=='evaluate':
        from .numpy_backend.faithful import FaithfulPPO
        _,metadata=FaithfulPPO.load(args.policy)
        saved_shield=metadata.get('shield_options',{'backend':'taylor-lookup'})
    if args.shield_backend is None:
        args.shield_backend=saved_shield.get('backend','taylor-lookup')
    if args.mode!='evaluate' and args.policy is not None:p.error('--policy is an evaluation input; use --initializer for a covered fresh-optimizer start')
    if args.model=='all' and (args.initializer is not None or args.initialization_data is not None):p.error('provide model-specific inputs with one model')
    if (args.initialization_data is not None or args.initialization_epochs is not None) and args.initializer is not None:
        p.error('initialization-data/epochs apply to pretraining, not to --initializer')
    names=MODELS if args.model=='all' else (args.model,)
    from .taylor_lookup.regenerate import ensure   # generated files: built when missing or out of date, else reused
    from . import workers
    ensure(workers=workers.parse(os.environ.get('CLARITY_WORKERS','auto')),force=args.regenerate_tables)
    import copy
    from .numpy_backend.dispatch import run
    for name in names:
        allowed=('taylor-lookup',)
        if args.shield_backend not in allowed:p.error('shield backend is incompatible with '+name)
    jobs=[]
    for name in names:
        options=copy.copy(args);options.model=name
        options.output=args.output/name if args.model=='all' else args.output
        options.shield_options=dict(backend=args.shield_backend)
        if options.output.exists():p.error('output directory already exists: '+str(options.output))
        jobs.append(options)
    for options in jobs:run(options)
    return 0
