"""Shared fixtures."""
import os
import pytest

# The support programs' window for the test bundles, in place of the design file's kf.support_suffix
# (300 for the pendulum, about an hour of processor time). The window sets only the tightness of
# the proposals; the bundle step checks every bound exactly, so a shorter window gives a larger,
# still verified radius in seconds (30 is too short: the pendulum shield then refuses at the start).
SUPPORT_SUFFIX = 60

# The generated files the tests read, built on first use and reused after (as the pipeline does):
# the shield tables (clarity.taylor_lookup.regenerate.ensure), and a short-trained rotary pendulum
# controller in <repository>-runs/test-controllers/ (CLARITY_PENDULUM_POLICIES names other
# controllers). The programs have no default controllers, so the tests name them explicitly.
from clarity.paths import ROOT as _ROOT
TEST_CONTROLLERS = _ROOT.parent/f'{_ROOT.name}-runs'/'test-controllers'
for _m in ('PENDULUM', 'MOTOR', 'BUCK'):
    os.environ.setdefault(f'CLARITY_{_m}_POLICIES', str(TEST_CONTROLLERS))
os.environ.setdefault('CLARITY_CONTROLLER_SEED', '45')


def pytest_sessionstart(session):
    import shutil, subprocess, sys
    from clarity import workers
    from clarity.taylor_lookup.regenerate import ensure
    ensure(workers=workers.parse(os.environ.get('CLARITY_WORKERS', 'auto')))
    controller = TEST_CONTROLLERS/'pendulum-45.npz'
    if os.environ['CLARITY_PENDULUM_POLICIES'] == str(TEST_CONTROLLERS) and not controller.exists():
        run = TEST_CONTROLLERS/'train-pendulum-45'
        shutil.rmtree(run, ignore_errors=True); TEST_CONTROLLERS.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(_ROOT/'pipeline.py'), '--mode', 'train', '--model', 'pendulum', '--seed', '45',
                        '--episodes', '2', '--schedule-episodes', '2', '--checkpoint-count', '2', '--eval-episodes', '2',
                        '--output', str(run)], cwd=_ROOT, check=True, stdout=subprocess.DEVNULL)
        shutil.copyfile(run/'best.npz', controller)


@pytest.fixture(scope='session')
def kf_bundles(tmp_path_factory):
    """build(device): the folder of a KF bundle built in a temporary folder from the SysML model and
    the design file, as the pipeline's kf-synthesis and bundles stages build it (the converged
    start, the CUSUM drift by the honest-score rule), with the support window SUPPORT_SUFFIX."""
    from clarity.design import load
    from clarity.verification.kf_synthesis import synthesize
    from clarity.verification.kf_repair import construct
    built = {}

    def build(device):
        if device not in built:
            root = tmp_path_factory.mktemp(f'kf-bundle-{device}')
            from clarity import workers as _workers
            workers = _workers.parse(os.environ.get('CLARITY_WORKERS', max(1, (os.cpu_count() or 2)-4)))
            with pytest.MonkeyPatch.context() as patch:
                patch.setitem(load(device)['kf'], 'support_suffix', SUPPORT_SUFFIX)
                synthesize(device, root/'synthesis', workers)
            construct(device, root/'synthesis', root/'bundles'/device/'synthesis')
            built[device] = root/'bundles'
        return built[device]
    return build
