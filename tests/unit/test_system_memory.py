"""What the system can still give to programs: the free RAM is not the whole answer where the system limits what it promises (commit).
A Windows laptop had 16.4 GB of RAM free and 3.7 GB of commit: a job sized by the first number does not start. FAKE data here."""
import types

import pytest

from hw_ai_probe import ai, benchmarks, contract, usage

MB = 1048576
MEMINFO = 'MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\nCommitLimit:    10240000 kB\nCommitted_AS:    9216000 kB\n'
SHORT = {'memory_mb': 32213, 'memory_available_mb': 16400, 'commit_limit_mb': 40000, 'commit_available_mb': 3700}


def test_windows_tells_the_commit_next_to_the_free_ram():
    """GlobalMemoryStatusEx always had both numbers, and only the RAM was told"""
    status = types.SimpleNamespace(ullTotalPhys=32213 * MB, ullAvailPhys=16400 * MB, ullTotalPageFile=40000 * MB, ullAvailPageFile=3700 * MB)
    assert usage.memory_from_status(status) == SHORT


def test_linux_tells_the_commit_only_when_the_kernel_enforces_it():
    """in the other modes the kernel promises past CommitLimit: the number would be read as a limit that does not exist"""
    assert usage.memory_from_meminfo(MEMINFO, '2\n') == {'memory_mb': 16000, 'memory_available_mb': 8000, 'commit_limit_mb': 10000, 'commit_available_mb': 1000}
    for mode in ('0\n', '1\n', None):
        assert usage.memory_from_meminfo(MEMINFO, mode) == {'memory_mb': 16000, 'memory_available_mb': 8000, 'commit_limit_mb': None, 'commit_available_mb': None}
    past = MEMINFO.replace('9216000', '99216000')                             # the mode changed with more already promised: nothing left, never negative
    assert usage.memory_from_meminfo(past, '2')['commit_available_mb'] == 0
    assert set(usage.memory_from_meminfo(None, None).values()) == {None}


@pytest.mark.parametrize('ram, commit, free', [(16400, 3700, 3700), (2000, 9000, 2000), (2000, None, 2000), (None, 3700, 3700), (2000, 0, 0), (None, None, None)])
def test_what_fits_is_the_smaller_of_the_two(ram, commit, free):
    assert usage.free_for_programs_mb({'memory_available_mb': ram, 'commit_available_mb': commit}) == free


def test_the_memory_row_shows_the_commit_and_the_others_do_not(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: dict(SHORT))
    inv = {'devices': [{'id': 'gpu.0', 'type': 'gpu', 'name': 'Fake', 'backends': []}]}
    rows = usage.read(system='Linux', cpu=dict, inventory=lambda: inv, readings=lambda: [])
    assert contract.validate(rows, 'get usage') == [] and contract.validate(usage.system_memory(), 'python: usage.system_memory()') == []
    assert [(r['device'], r['commit_available_mb'], r['commit_limit_mb']) for r in rows] == [('memory', 3700, 40000), ('cpu.0', None, None), ('gpu.0', None, None)]
    assert rows[0]['memory_used_mb'] == 32213 - 16400                         # the RAM in use is still the RAM


def test_the_benchmarks_size_by_what_the_system_can_give(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: dict(SHORT))
    assert benchmarks._available_mb() == 3700
    ctx = types.SimpleNamespace(cache_mb=lambda: 504.0, memory=lambda: dict(SHORT))
    sizes, problem = ai.host_bandwidth_sizes(ctx, 'CPU')                       # 1024 MB would fit the free RAM, not the commit
    assert sizes is None and '3700 MB' in problem['problem']
