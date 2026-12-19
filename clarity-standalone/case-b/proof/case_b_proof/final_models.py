"""Chronological composition using checked, explicitly scoped numeric contracts.

R1 clauses concern completed actual numeric helpers. R2 clauses concern the
same admitted box/input. No mathematical history/domain predicate is an
additional runtime guard. The protected loop starts at the converged start
(Assumption A): the filter's epoch before the first decision is the algebraic
epoch -1, and the INIT premises are the converged start's (the Case B episode
certificate discharges them for every SysML start).
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .preservation_models import number


def conjunction(parts):
    return '('+' & '.join('('+p+')' for p in parts)+')'


def interval(name,lo,hi):
    return f'{name} >= {number(lo)} & {name} <= {number(hi)}'


def region_parts(context,prefix):
    return [interval(prefix+str(i),*limits) for i,limits in enumerate(context['region_limits'])]


def actuator(context,current,previous):
    return conjunction([interval(current,*context['input_limits'])])


def protected_model(context,case,*,broken=None):
    """Induction over the successful source call trace, with terminal failures.

    INVAR clauses are imports of separately checked numeric contracts. The
    named INVARSPEC proves their chronological premises; none is an extra
    runtime check. The real gate updates come from the application's rules().
    """
    from clarity.verification.kf_protocol import rules, STATE_TYPES
    from .source_trace import ORDER
    n=len(case['runtime_radius']);core=len(context['region_limits'])
    guards,updates=rules()
    stages=list(dict.fromkeys([p for pair in ORDER.values() for p in pair]))+['stopped']
    rows=['MODULE main','FROZENVAR start_epoch : integer;',
          f'INIT start_epoch = {context["start_epoch"]}',
          'VAR stage : {'+', '.join('m_'+s for s in stages)+'};']
    rows += [f'VAR {name} : {kind};' for name,kind in STATE_TYPES.items()]
    rows += ['VAR helper_ok : boolean;','VAR history_valid : boolean;','VAR observed_equations : boolean;',
             'VAR observed_valid : boolean;','VAR facts_valid : boolean;','VAR authorized_value : boolean;',
             'VAR cusum : real;','VAR energy : real;','VAR proposed_cusum : real;',
             'VAR command : integer;','VAR proposed_command : integer;',
             'VAR physical_input : real;','VAR preview_input : real;','VAR executed_input : real;',
             'VAR pending_step : integer;','VAR pending_phase : {idle,expired};',
             'VAR physical_holds : integer;','VAR whole_hold_safe : boolean;','VAR hold_domain_ok : boolean;',
             'VAR snapshot_epoch : integer;','VAR filter_epoch : integer;','VAR packet_source_epoch : integer;']
    rows += ['VAR previous_input : real;']
    for i in range(core):rows += [f'VAR core_{i} : real;',f'VAR endpoint_{i} : real;']
    for i in range(n):rows += [f'VAR raw_{i} : real;',f'VAR saved_raw_{i} : real;',
                              f'VAR conversion_{i} : real;',f'VAR saved_conversion_{i} : real;']
    for i in range(len(case['initial_error'])):rows += [f'FROZENVAR initial_error_{i} : real;']
    free=context.get('free_coordinate')
    if free:
        delta=Q(free['period'])*Q(free['derivative_bound']);start=abs(Q(free['initial']))
        rows += ['VAR free_position : real;','VAR free_increment : real;','VAR free_offset : real;']
    rows += ['DEFINE',f'  horizon := {context["horizon"]};',
             '  bundle_ok := TRUE; initialization_ok := TRUE; binding_ok := TRUE;',
             '  alarm := FALSE; packet_epoch := step + 1; check_epoch := snapshot_epoch;',
             '  shield_ok := facts_valid; endpoint_ok := facts_valid; actuator_ok := facts_valid; enclosure_ok := facts_valid;',
             '  candidate_action := command; action_finite := TRUE; dispatch_epoch := snapshot_epoch; delivered_action := command;',
             '  advancing := stage = m_authorized;',
             '  current_domain := '+conjunction(region_parts(context,'core_'))+';',
             '  endpoint_domain := '+conjunction(region_parts(context,'endpoint_'))+';',
             '  admitted_input := '+actuator(context,'physical_input','previous_input')+';',
             '  covered := '+conjunction([f'saved_raw_{i} - saved_conversion_{i} >= -{number(r)} & saved_raw_{i} - saved_conversion_{i} <= {number(r)}' for i,r in enumerate(case['runtime_radius'])])+';',
             '  raw_valid := '+conjunction([interval(f'saved_raw_{i}',-Q(r),r) for i,r in enumerate(case['raw_bounds'])])+';',
             '  conversion_valid := '+conjunction([interval(f'saved_conversion_{i}',-Q(r),r) for i,r in enumerate(case['conversion'])])+';',
             '  initial_error_valid := '+conjunction([interval(f'initial_error_{i}',-Q(r),r) for i,r in enumerate(case['initial_error'])])+';']
    rows += ['  candidate_valid := TRUE;']
    if free:
        rows += [f'  prefix_bound := {number(start)} + {number(delta)} * (start_epoch + {context["delay"]+1} + physical_holds);',
                 f'  free_domain := {interval("free_position",-Q(free["allocated"]),free["allocated"])};',
                 f'  hold_free_domain := {interval("free_position + free_offset",-Q(free["allocated"]),free["allocated"])};']
    else:rows += ['  free_domain := TRUE; hold_free_domain := TRUE;']
    for event in ('observe','certify','execute'):
        rows.append('  gate_'+event+' := '+guards[event].smv()+';')
    # R1: successful observation uses the previous certified history/domain.
    # Retained score is arbitrary at INIT and is updated by the exact CUSUM.
    rows += ['INVAR stage = m_ready & helper_ok -> energy >= 0.0',
             f'INVAR stage = m_ready & helper_ok -> proposed_cusum = case cusum + energy - {number(context["drift"])} >= 0.0 : cusum + energy - {number(context["drift"])}; TRUE : 0.0; esac',
             f'INVAR stage = m_ready & helper_ok -> {interval("proposed_cusum",0,context["threshold"])}',
             'INVAR stage = m_ready & helper_ok & history_valid & current_domain & candidate_valid -> observed_equations']
    pre='stage = m_gated & helper_ok & history_valid & observed_valid & current_domain & candidate_valid'
    for i,bound in enumerate(case['raw_bounds']):rows += [f'INVAR {pre} -> {interval("raw_"+str(i),-Q(bound),bound)}']
    # R1 conversion is imported ONLY after successful facts admission.
    for i,bound in enumerate(case['conversion']):rows += [f'INVAR stage = m_previewed & helper_ok -> {interval("conversion_"+str(i),-Q(bound),bound)}']
    rows += ['INVAR stage = m_previewed & helper_ok -> admitted_input']
    # R2: the exact saved box and converted physical input are the guard and
    # plant arguments, including holds whose postcommit helper later raises.
    input_condition='' if broken=='input' else ' & executed_input = physical_input'
    rows += ['INVAR advancing -> executed_input = physical_input'+(' + 1.0' if broken=='input' else ''),
             'INVAR advancing & facts_valid & covered & current_domain'+input_condition+' -> whole_hold_safe & endpoint_domain & hold_domain_ok']
    if free:
        rows += [f'INVAR advancing & facts_valid & covered & current_domain{input_condition} -> {interval("free_increment",-delta,delta)} & {interval("free_offset",-delta,delta)}']
    rows += ['ASSIGN','  init(stage) := m_ready;','  init(phase) := idle;','  init(step) := 0;',
             '  init(verified) := TRUE;','  init(estimate_epoch) := -1;','  init(checked_epoch) := -1;','  init(checked_action) := 0;',
             '  init(history_valid) := TRUE;','  init(observed_valid) := FALSE;','  init(facts_valid) := FALSE;',
             '  init(authorized_value) := FALSE;','  init(command) := 0;','  init(physical_input) := 0.0;',
             '  init(pending_step) := 0;','  init(pending_phase) := idle;','  init(physical_holds) := 0;',
             '  init(snapshot_epoch) := -1;','  init(filter_epoch) := start_epoch;',
             '  init(packet_source_epoch) := start_epoch + 1;',
             '  next(cusum) := case stage = m_ready & helper_ok : proposed_cusum; TRUE : cusum; esac;',
             '  next(filter_epoch) := case stage = m_ready & helper_ok : packet_source_epoch; TRUE : filter_epoch; esac;',
             '  next(packet_source_epoch) := case advancing : packet_source_epoch + 1; TRUE : packet_source_epoch; esac;',
             '  next(snapshot_epoch) := case stage = m_gated & helper_ok : step + 1; TRUE : snapshot_epoch; esac;',
             '  next(observed_valid) := case stage = m_ready & helper_ok : history_valid & observed_equations; TRUE : observed_valid; esac;',
             '  next(facts_valid) := case stage = m_previewed : helper_ok; stage = m_ready : FALSE; TRUE : facts_valid; esac;',
             '  next(authorized_value) := case stage = m_checked : gate_execute; stage = m_ready : FALSE; TRUE : authorized_value; esac;',
             '  next(command) := case stage = m_centered & helper_ok : proposed_command; TRUE : command; esac;',
             '  next(physical_input) := case stage = m_selected & helper_ok : preview_input; TRUE : physical_input; esac;',
             '  next(previous_input) := case advancing : executed_input; TRUE : previous_input; esac;',
             '  next(pending_step) := case stage = m_checked & gate_execute : '+updates['execute']['step'].smv()+'; TRUE : pending_step; esac;',
             '  next(pending_phase) := case stage = m_checked & gate_execute : '+updates['execute']['phase'].smv()+'; TRUE : pending_phase; esac;',
             '  next(physical_holds) := case advancing : physical_holds + 1; TRUE : physical_holds; esac;']
    closure='history_valid & observed_valid & hold_domain_ok & endpoint_domain & hold_free_domain'
    if broken=='history':closure='FALSE'
    rows += ['  next(history_valid) := case advancing : '+closure+'; TRUE : history_valid; esac;']
    for i in range(core):rows += [f'  next(core_{i}) := case advancing : endpoint_{i}; TRUE : core_{i}; esac;']
    for i in range(n):
        rows += [f'  init(saved_raw_{i}) := 0.0;',f'  init(saved_conversion_{i}) := 0.0;',
                 f'  next(saved_raw_{i}) := case stage = m_gated & helper_ok : raw_{i}'+(' + 1.0' if broken=='radius' else '')+f'; TRUE : saved_raw_{i}; esac;',
                 f'  next(saved_conversion_{i}) := case stage = m_previewed & helper_ok : conversion_{i}; TRUE : saved_conversion_{i}; esac;']
    if free:rows += ['  next(free_position) := case advancing : free_position + free_increment; TRUE : free_position; esac;']
    # Generate actual rule updates for observe/certify. execute is computed
    # before commit and installed only in the source postcommit phase.
    for name in STATE_TYPES:
        entries=[]
        if name=='phase':entries.append('stage = m_post & helper_ok : pending_phase;')
        if name=='phase':entries.append('stage != m_stopped & next(stage) = m_stopped : halted;')
        for event,stage in (('observe','seen'),('certify','facts_ready')):
            if name in updates[event]:entries.append(f'stage = m_{stage} & gate_{event} : '+updates[event][name].smv()+';')
        if name=='step':entries.append('stage = m_post & helper_ok : pending_step;')
        rows.append(f'  next({name}) := case '+' '.join(entries)+f' TRUE : {name}; esac;' if entries else f'  next({name}) := {name};')
    rows += ['  next(stage) := case',
             '    stage = m_ready & phase != idle : m_stopped;',
             '    stage = m_seen & !gate_observe : m_stopped;',
             '    stage = m_facts_ready & !gate_certify : m_stopped;',
             '    stage = m_checked & !gate_execute : m_stopped;']
    for event,(before,after) in ORDER.items():
        if event in ('gate_observe','gate_certify','authorize'):
            rows.append(f'    stage = m_{before} : m_{after};')
        else:rows += [f'    stage = m_{before} & !helper_ok : m_stopped;',f'    stage = m_{before} : m_{after};']
    rows += ['    stage = m_post & !helper_ok : m_stopped;',
             '    stage = m_post & pending_phase = expired : m_stopped;',
             '    stage = m_post : m_ready;','    TRUE : stage; esac;']
    rows += ['INIT '+interval('cusum',0,context['threshold']),
             'INIT current_domain','INIT initial_error_valid',
             'INIT '+interval('previous_input',*context['input_limits'])]
    if free:
        rows += [f'INIT free_position >= -({number(start)} + {number(delta)} * (start_epoch + {context["delay"]+1})) & free_position <= {number(start)} + {number(delta)} * (start_epoch + {context["delay"]+1})']
    advanced='stage = m_centered | stage = m_selected | stage = m_previewed | stage = m_facts_ready | stage = m_checked | stage = m_authorized | stage = m_post'
    admitted='stage = m_facts_ready | stage = m_checked | stage = m_authorized | stage = m_post'
    clauses=[('start',f'start_epoch = {context["start_epoch"]}'),
             ('step','step >= 0 & step <= horizon'),('count','physical_holds >= 0 & physical_holds <= horizon'),
             ('history','history_valid'),('core','current_domain'),('candidate','candidate_valid'),
             ('cusum',interval('cusum',0,context['threshold'])),('initial','initial_error_valid'),('free','free_domain'),
             ('accepted_equations',advanced+' -> observed_valid'),('raw',advanced+' -> raw_valid'),
             ('coverage',admitted+' -> facts_valid & covered & conversion_valid'),
             ('dispatch','advancing -> authorized_value & facts_valid & covered & verified & phase = checked & checked_action = command & snapshot_epoch = checked_epoch & snapshot_epoch = estimate_epoch'),
             ('input','advancing -> executed_input = physical_input'),
             ('actuator',admitted+' -> admitted_input'),
             ('previous_input',interval('previous_input',*context['input_limits'])),
             ('safety','advancing -> whole_hold_safe & hold_domain_ok & hold_free_domain & endpoint_domain'),
             ('hold_clock','stage = m_post -> physical_holds = step + 1'),
             ('clock','stage != m_post & stage != m_stopped -> physical_holds = step'),
             ('observation_clock','stage = m_ready -> filter_epoch = start_epoch + step & packet_source_epoch = filter_epoch + 1'),
             ('snapshot_clock',advanced+' -> filter_epoch = start_epoch + step + 1 & snapshot_epoch = step + 1'),
             ('protocol','stage = m_ready -> phase = idle & step < horizon'),
             ('termination','stage = m_stopped -> !advancing')]
    clauses += [('active_step','stage != m_stopped -> step < horizon'),
                ('observed_history','stage = m_seen | stage = m_gated -> observed_valid'),
                ('filter_clock','stage = m_seen | stage = m_gated -> filter_epoch = start_epoch + step + 1'),
                ('packet_clock','stage != m_post & stage != m_stopped -> packet_source_epoch = start_epoch + step + 1'),
                ('post_packet_clock','stage = m_post -> packet_source_epoch = start_epoch + step + 2'),
                ('estimate_epoch','stage = m_gated | '+advanced+' -> estimate_epoch = step + 1'),
                ('checked_snapshot','stage = m_checked | stage = m_authorized | stage = m_post -> checked_epoch = snapshot_epoch & checked_action = command'),
                ('pending','stage = m_authorized | stage = m_post -> pending_step = step + 1 & pending_phase = case step + 1 < horizon : idle; TRUE : expired; esac')]
    for gate_phase,members in (('idle',('ready','seen')),('observed',('gated','centered','selected','previewed','facts_ready')),('checked',('checked','authorized','post'))):
        clauses.append(('phase_'+gate_phase,' | '.join('stage = m_'+s for s in members)+' -> phase = '+gate_phase))
    if free:clauses.append(('free_prefix','free_position >= -prefix_bound & free_position <= prefix_bound'))
    rows += ['INVARSPEC NAME chronological_protected_composition := '+conjunction([p for _,p in clauses])+';']
    return '\n'.join(rows)+'\n',dict(clauses=dict(clauses),macro_order=ORDER,
        contract_imports=['R1-accepted-history','R1-admitted-conversion','R2-protected-hold','R2-source-domain'],
        exports=['every-invoked-hold-safe','source-domain-induction','terminal-no-dispatch'],
        start_premises=['start-epoch','retained-cusum','current-domain','initial-error','previous-input']+(['free-position'] if free else []))
