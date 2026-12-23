"""run benchmark vram: where the memory of the card really ends, from the steps of the job."""
import json, types

import pytest

from chip_fakes import INV, QUIET, plugin
from hw_ai_probe import contract, vram
from hw_ai_probe.console import Error


def steps(*rates, size=1024): return [{'held_mb': size * (i + 1), 'bandwidth_gb_s': r, 'checked': True} for i, r in enumerate(rates)]


def measure(answer, devices=None):
    ctx = types.SimpleNamespace(run_cmd=lambda cmd, timeout: answer if isinstance(answer, (str, type(None))) else 'a warning\n' + json.dumps(answer))
    r = vram.measure(INV, ctx, devices, plugins=plugin(), **QUIET)
    assert contract.validate(r, 'run benchmark vram') == []
    return r, r['devices'][0]


def test_the_limit_is_the_last_step_read_at_full_speed():
    """the Windows driver accepts blocks past the card and moves part to the RAM: the last block accepted is not the limit"""
    r, row = measure({'memory_mb': 8188, 'free_memory_mb': 7100, 'steps': steps(200.0, 210.0, 205.0, 30.0), 'ended': 'size'})
    assert (row['usable_memory_mb'], row['limited_by'], row['spill_bandwidth_gb_s'], row['memory_bandwidth_gb_s']) == (3072, 'spill', 30.0, 210.0)
    assert r['checked'] and [d['device'] for d in r['devices']] == ['gpu.0']      # only the chip with memory of its own


def test_a_block_past_the_size_of_the_card_is_not_on_the_card():
    _, row = measure({'memory_mb': 2048, 'free_memory_mb': 1848, 'steps': steps(3.0, 3.0, 3.0), 'ended': 'size'})
    assert (row['usable_memory_mb'], row['limited_by']) == (2048, 'spill')


def test_a_card_that_refuses_the_next_block():
    _, row = measure({'memory_mb': 8188, 'free_memory_mb': 7100, 'steps': steps(200.0, 200.0), 'ended': 'refused'})
    assert (row['usable_memory_mb'], row['limited_by'], row['spill_bandwidth_gb_s']) == (2048, 'refused', None)


def test_wrong_data_does_not_check():
    s = steps(200.0, 200.0); s[1]['checked'] = False
    r, row = measure({'memory_mb': 8188, 'free_memory_mb': 7100, 'steps': s})
    assert not r['checked'] and row['usable_memory_mb'] == 1024 and row['limited_by'] == 'wrong data' and 'did not match' in row['check']


def test_no_answer_is_a_problem():
    r, row = measure(None)
    assert not r['checked'] and 'no answer' in row['problem'] and row['hint']


def test_a_chip_that_uses_the_ram_is_refused_by_name():
    for device in ('cpu.0', 'gpu.1'):
        with pytest.raises(Error) as e: measure({}, [device])
        assert device in e.value.message and 'run benchmark memory' in e.value.hint
