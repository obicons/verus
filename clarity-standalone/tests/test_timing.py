"""Every stage is timed in its own process, on Linux and macOS alike (clarity/timing.py)."""
import re
import sys

from clarity.timing import run_timed


def test_run_timed_records_the_fields_the_readers_use(tmp_path):
    record = tmp_path/'x.time'
    rc = run_timed([sys.executable, '-c', 'b = bytearray(50_000_000); import sys; sys.exit(3)'], record)
    text = record.read_text()
    assert rc == 3 and 'Exit status: 3' in text
    rss = int(re.search(r'Maximum resident set size \(kbytes\): (\d+)', text).group(1))
    assert 45_000 < rss < 2_000_000            # kilobytes on either platform
    assert re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): \d+:\d\d\.\d\d', text)
