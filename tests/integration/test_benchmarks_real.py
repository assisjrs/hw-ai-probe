"""the tests of test_benchmarks.py that read the real machine (the result varies per machine; only the format and the verification)."""
import hashlib, os

import pytest

from hw_ai_probe import benchmarks
from hw_ai_probe.console import Error

KEYS = {'benchmark', 'device', 'result', 'elapsed_s', 'checked', 'check'}


def test_real_uncached_read_checks_the_hash_or_refuses_with_oserror(tmp_path):
    path = tmp_path / 'sample.bin'; data = os.urandom(3 * benchmarks.MB); path.write_bytes(data)
    try: h, secs = benchmarks._read_uncached(str(path), benchmarks.DISK_CHUNK)
    except OSError: pytest.skip('this system or folder refuses unbuffered reads (the fallback covers it)')
    assert h == hashlib.sha256(data).hexdigest() and secs > 0


def test_small_real_benchmarks_give_the_format_and_check(tmp_path):
    m = benchmarks.memory(size_mb=16, target_time_s=0.05)
    d = benchmarks.disk(str(tmp_path), size_mb=16)
    assert m['checked'] is True and d['checked'] is True and m['result']['thread_count'] >= 1
    assert d['result']['read_mode'] in ('unbuffered', 'buffered') and KEYS <= set(m) and KEYS <= set(d) and os.listdir(tmp_path) == []
