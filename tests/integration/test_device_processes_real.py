"""the programs that use each chip of the real machine; only the shape: the programs vary by machine, and a machine may not say them"""
import pytest

from hw_ai_probe import contract, device_processes
from hw_ai_probe.console import Error


def test_the_real_programs_of_each_chip():
    try: rows = device_processes.read()
    except Error as e: assert e.hint; pytest.skip('this machine does not say which programs use its chips')
    assert contract.validate(rows, 'get device-processes') == []
    assert all(r['utilization_pct'] is None or 0 <= r['utilization_pct'] <= 100 for r in rows)
