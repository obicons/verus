"""Order-preserving process map for independent exact certificate checks.

Each item is checked by the same exact function as before; only the work is
spread over processes (fork). Results come back in input order, so every
downstream comparison, maximum and hash is unchanged. CLARITY_WORKERS sets the
process count (clarity/workers.py; default 1, which runs inline).
"""
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

_G = {}


def _init(fn, shared):
    _G['fn'], _G['shared'] = fn, shared


def _call(item):
    return _G['fn'](_G['shared'], item)


def pmap(fn, shared, items):
    items = list(items)
    from clarity.workers import count
    workers = count()
    if workers <= 1 or len(items) < 16:
        return [fn(shared, item) for item in items]
    with ProcessPoolExecutor(min(workers, len(items)), mp_context=mp.get_context('fork'),
                             initializer=_init, initargs=(fn, shared)) as pool:
        return list(pool.map(_call, items, chunksize=max(1, len(items)//(workers*4))))
