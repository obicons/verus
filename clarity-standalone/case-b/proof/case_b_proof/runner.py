"""Use explicit one-step induction for supplied conjunctive invariants."""
import hashlib
import json
import re
import subprocess
import time


def run_job(job, output, nuxmv, timeout):
    if job.engine not in ('induction','ic3-full'):
        from tools.prove_kf_shields import run_job as existing
        return existing(job, output, nuxmv, timeout)
    directory = output/job.name
    directory.mkdir()
    source = directory/'model.smv'
    model=job.source
    if job.expected=='counterexample':
        model='\n'.join(line for line in model.splitlines() if not line.startswith('INVARSPEC') or
                        'NAME '+job.selected_property+' :=' in line)+'\n'
    source.write_text(model)
    command = directory/'check.cmd'
    command.write_text('set on_failure_script_quits 1\nread_model -i '+source.name+
                       '\ngo_msat\n'+('msat_check_invar_bmc -a classic' if job.engine=='induction' else 'check_invar_ic3')+'\nquit\n')
    start = time.monotonic()
    try:
        run = subprocess.run([str(nuxmv), '-source', str(command.resolve())], cwd=directory,
                             text=True, capture_output=True, timeout=timeout)
        transcript, code = run.stdout+run.stderr, run.returncode
    except subprocess.TimeoutExpired as error:
        transcript, code = 'TIMEOUT\n'+str(error), 124
    (directory/'nuxmv.txt').write_text(transcript)
    outcomes = re.findall(r'^-- invariant\b.*? is (true|false)(?:,[^\n]*)?$', transcript, re.M | re.S)
    expected = len(re.findall(r'^INVARSPEC', model, re.M))
    failed = re.search(r'(?im)^.*(?:syntax error|aborting|type error|not supported|Error:).*$', transcript)
    status = ('proved' if code == 0 and not failed and expected > 0 and len(outcomes) == expected
              and all(x == 'true' for x in outcomes) else
              'counterexample' if code==0 and not failed and 'false' in outcomes else 'failed')
    result = dict(name=job.name, expected=job.expected, status=status, passed=status == job.expected,
                  statement=job.statement, dependencies=list(job.dependencies), invariants=expected,
                  true=outcomes.count('true'), false=outcomes.count('false'), returncode=code,
                  smv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), seconds=time.monotonic()-start,
                  engine='MathSAT classic induction; exact base case and one-step inductive case' if job.engine=='induction' else 'MathSAT IC3')
    (directory/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    return result
