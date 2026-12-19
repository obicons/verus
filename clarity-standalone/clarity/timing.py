"""Run a program and record its wall time and resource use, on Linux and macOS alike.

The record is the child's own resource use as the operating system reports it when the child is
reaped (os.wait4, the call GNU time makes), written in the lines of `/usr/bin/time -v` that the
readers use (Elapsed, User and System time, Maximum resident set size in kbytes, Exit status), so
one format serves every platform. ru_maxrss is in kilobytes on Linux and in bytes on macOS."""
import os
import subprocess
import sys
import time
from pathlib import Path

from clarity.paths import shown_argv


def _elapsed(seconds):
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    return f'{h}:{m:02d}:{s:05.2f}' if h else f'{m}:{s:05.2f}'


def run_timed(argv, record, **popen):
    """Run argv (subprocess.Popen keywords: stdout, stderr, cwd, env) to its end, write its
    resource use to the file `record` and return its exit status."""
    started = time.monotonic()
    child = subprocess.Popen([str(a) for a in argv], **popen)
    try:
        _, status, usage = os.wait4(child.pid, 0)
    except BaseException:
        child.kill(); child.wait(); raise
    child.returncode = os.waitstatus_to_exitcode(status)
    wall = time.monotonic()-started
    rss_kb = usage.ru_maxrss//1024 if sys.platform == 'darwin' else usage.ru_maxrss
    lines = [f'\tCommand being timed: "{" ".join(shown_argv([str(a) for a in argv]))}"',
             f'\tUser time (seconds): {usage.ru_utime:.2f}',
             f'\tSystem time (seconds): {usage.ru_stime:.2f}',
             f'\tElapsed (wall clock) time (h:mm:ss or m:ss): {_elapsed(wall)}',
             f'\tMaximum resident set size (kbytes): {rss_kb}',
             f'\tExit status: {child.returncode}']
    with open(Path(record), 'w') as f:
        f.write('\n'.join(lines)+'\n')
    return child.returncode
