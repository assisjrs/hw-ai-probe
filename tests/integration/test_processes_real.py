"""The memory of the processes of this machine: this very process must be there, with the numbers that the reading of one process gives."""
import os, platform, subprocess, sys

import pytest

from hw_ai_probe import contract, processes

HELD_MB = 200
pytestmark = pytest.mark.skipif(platform.system() not in ('Windows', 'Linux'), reason='read on Windows and Linux')


def test_the_reading_has_this_process_with_its_memory():
    rows = processes.read(); mine = next(r for r in rows if r['pid'] == os.getpid()); now, peak = processes.memory_mb(os.getpid())
    assert contract.validate(rows, 'get processes') == [] and len({r['pid'] for r in rows}) == len(rows)
    assert mine['name'] and abs(mine['memory_used_mb'] - now) < 50 and abs(mine['peak_memory_used_mb'] - peak) < 50
    if os.name == 'nt': assert next(r for r in rows if r['pid'] == 4)['name'] == 'System' and mine['commit_used_mb'] <= mine['peak_commit_used_mb']


def test_memory_reserved_and_never_used_counts_as_commit_on_windows():
    """the case that the RAM does not show: a program holding commit that it never touched"""
    if os.name != 'nt': pytest.skip('the kernel of Linux does not say the commit of a process')
    code = ('import ctypes, sys; k = ctypes.WinDLL("kernel32"); k.VirtualAlloc.restype = ctypes.c_void_p\n'
            'k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]\n'
            f'print("ready" if k.VirtualAlloc(None, {HELD_MB} << 20, 0x3000, 4) else "refused", flush=True); sys.stdin.read()')
    with subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        assert p.stdout.readline().strip() == 'ready'
        family = processes.tree(p.pid); rows = [r for r in processes.read() if r['pid'] in family]; p.stdin.close()
    assert max(r['commit_used_mb'] for r in rows) >= HELD_MB > max(r['memory_used_mb'] for r in rows), rows
