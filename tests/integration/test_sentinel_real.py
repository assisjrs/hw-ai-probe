"""the tests of test_sentinel.py that read the real machine (the result varies by machine; only the shape and the check)."""
import json, subprocess, sys

import pytest

from hw_ai_probe import sentinel as s


def test_real_pid_alive_and_dead():
    import os, subprocess
    assert s.process_alive(os.getpid()) is True
    p = subprocess.Popen([sys.executable, '-c', 'pass']); p.wait()
    assert s.process_alive(p.pid) is False
