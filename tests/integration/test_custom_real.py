"""The benchmark of a given program with the real sensors and process readings of this machine (only the format and the check)."""
import sys

from hw_ai_probe import contract, custom, inventory, processes


def test_a_real_run_with_the_real_readings(tmp_path):
    expected = tmp_path / 'e.txt'; expected.write_text('ok')
    inv = inventory.collect()
    r = custom.measure(inv, [sys.executable, '-c', "import time; time.sleep(1.5); print('ok')"], str(expected), device=inv['devices'][0]['id'])
    assert contract.validate(r, 'run benchmark custom') == [] and r['checked'] is True and r['sample_count'] >= 1
    assert {'memory', 'cpu.0'} <= {u['device'] for u in r['usage']}


def test_the_memory_of_this_process():
    import os
    now, peak = processes.memory_mb(os.getpid()) or (None, None)
    if sys.platform != 'darwin': assert 1 < now <= peak * 1.05 and peak < 100000
    assert processes.memory_mb(2 ** 22 + 12345) is None                    # above the largest pid
