"""the tests of test_sentinel.py that read the real machine (the result varies by machine; only the shape and the check)."""
import json, subprocess, sys

import pytest

from hw_ai_probe import sentinel as s


def test_real_pid_alive_and_dead():
    import os, subprocess
    assert s.process_alive(os.getpid()) is True
    p = subprocess.Popen([sys.executable, '-c', 'pass']); p.wait()
    assert s.process_alive(p.pid) is False


@pytest.mark.skipif(sys.platform == 'darwin', reason='the RAM of a process is not read on macOS')
def test_the_ram_of_a_real_command_and_its_child_is_in_the_run(tmp_path):
    """the program that holds the memory is often the child of the one that was started: 150 MB there must appear in the run"""
    from hw_ai_probe import run_memory
    log = str(tmp_path / 'runs.jsonl')
    child = "import time; x = b'x' * (150 << 20); time.sleep(1.5)"
    code = s.watch_process(log, 'job', [sys.executable, '-c', f'import subprocess, sys; subprocess.run([sys.executable, "-c", {child!r}])'],
                           memory=run_memory.watcher({'devices': []}))
    assert code == 0 and 150 <= s.health(log)[0]['process_memory_mb'] < 600
