#!/usr/bin/env python3
"""Run CLARITY: single runs (--mode) or the pipeline's stages (--stages); --help lists the options."""
import os
# One BLAS kernel set on every x86-64 machine, before numpy loads OpenBLAS (every stage program inherits it):
# OpenBLAS picks its kernels by CPU, and its AVX-512 products round differently from the AVX2 ones,
# so a bundle or table built on one machine would not reconstruct bit for bit on another. Haswell is
# AVX2 with FMA, which every x86-64 compute machine has (clarity/taylor_lookup/regenerate.py pins the same).
# An arm64 machine (macOS) uses its own BLAS: its floats match other arm64 machines, not x86-64 ones.
# The fixed L2 size goes with the Haswell kernels: without it OpenBLAS 0.3.34 sizes its blocks from the
# machine's cache, and on some processors (AMD Zen 5) it crashes or rounds differently. One BLAS thread
# per process: the pipeline's parallelism is its worker processes (--workers).
if __import__('platform').machine() in ('x86_64', 'AMD64'):
    os.environ['OPENBLAS_CORETYPE'] = 'Haswell'
    os.environ['OPENBLAS_L2_SIZE'] = '256'
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from clarity.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
