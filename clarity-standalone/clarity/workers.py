"""The worker processes a pipeline program may use: CLARITY_WORKERS, which pipeline.py --workers
sets for every stage (default 1: one core; 'auto': every core of the machine). Every process pool
of the pipeline is at most this size. A single run (--mode) and the tests build missing shield
tables with every core unless CLARITY_WORKERS is set. The results do not depend on it: the pools run independent
tasks and return their results in task order."""
import os


def available():
    """Every core this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def parse(value):
    """A --workers value: a positive count, or 'auto' (available())."""
    if str(value) == 'auto':
        return available()
    n = int(value)
    if n < 1:
        raise ValueError('workers must be positive')
    return n


def count():
    """The worker budget of this program (CLARITY_WORKERS, default 1)."""
    return parse(os.environ.get('CLARITY_WORKERS', '1'))


def cap(n):
    """A pool of at most n workers within the budget."""
    return max(1, min(int(n), count()))
