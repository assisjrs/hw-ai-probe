"""A benchmark in a process of its own with the real inventory and readings of this machine (only the format and the check)."""
import sys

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
