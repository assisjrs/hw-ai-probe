"""A benchmark in a process of its own with the real inventory and readings of this machine (only the format and the check)."""
import json, os, subprocess, sys, venv

import pytest

from hw_ai_probe import benchmark_process, contract
from hw_ai_probe.console import Error


def test_a_real_benchmark_that_needs_the_inventory(tmp_path):
    (tmp_path / 'expected.txt').write_text('ok')                          # a relative path counts from the folder given
    r = benchmark_process.run('custom', ['cpu.0'], {'expected': 'expected.txt'}, command=[sys.executable, '-c', "print('ok')"], timeout_s=300, cwd=str(tmp_path))
    assert contract.validate(r, 'run benchmark custom') == [] and r['checked'] is True and r['device'] == 'cpu.0'


def test_a_device_that_does_not_exist_is_the_error_of_the_command():
    with pytest.raises(Error, match='unknown device: gpu.99') as e: benchmark_process.run('image', ['gpu.99'], timeout_s=300)
    assert 'get devices' in e.value.hint


LEAVES_A_FILE = """import os, sys, tempfile
sys.path.insert(0, sys.argv[1])
from hw_ai_probe import benchmarks
os.close(tempfile.mkstemp(prefix=benchmarks.scratch_prefix(), dir='.')[0]); print(sys.prefix, file=sys.stderr, flush=True); os._exit(7)"""
CALLER = """import json, os, sys
sys.path.insert(0, sys.argv[1])
from hw_ai_probe import benchmark_process as bp
from hw_ai_probe.console import Error
bp.START, lines = sys.argv[2], []
try: bp.run('disk', options={'folder': '.'}, cwd=sys.argv[3], timeout_s=60, echo=lines.append)
except Error as e: print(json.dumps([e.message, os.listdir(sys.argv[3]), [os.path.realpath(x) for x in lines], os.path.realpath(sys.prefix)]))"""


def test_in_a_virtual_environment_the_files_of_a_stopped_benchmark_are_removed(tmp_path):
    """on Windows the python.exe of a virtual environment starts the real Python in another process: with the PID of the first, the files of the
    second (gigabytes, for the disk) stayed in the folder. The child still has to be of that environment"""
    venv.create(tmp_path / 'env', with_pip=False); (tmp_path / 'folder').mkdir()
    python = tmp_path / 'env' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    p = subprocess.run([str(python), '-c', CALLER, benchmark_process.ROOT, LEAVES_A_FILE, str(tmp_path / 'folder')], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    message, left, prefixes, prefix = json.loads(p.stdout)
    assert 'exit code 7' in message and left == [] and prefixes == [prefix] == [os.path.realpath(tmp_path / 'env')]
