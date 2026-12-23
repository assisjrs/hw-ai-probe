"""run benchmark image: the row of a chip from the answer of its job."""
import json, types

from chip_fakes import INV, QUIET, plugin
from hw_ai_probe import contract, image


def measure(tests):
    ctx = types.SimpleNamespace(run_cmd=lambda cmd, timeout: json.dumps({'tests': tests, 'check': 'c'}))
    r = image.measure(INV, ctx, ['gpu.0'], plugins=plugin(), **QUIET)
    assert contract.validate(r, 'run benchmark image') == []
    return r, r['devices'][0]


def one(test, fps): return {'test': test, 'image_fps': fps, 'latency_ms': fps and 1000 / fps, 'error_pct': 0.1, 'checked': fps is not None}


def test_the_row_is_the_chain_of_effects():
    r, row = measure([one('blur', 400.0), one(image.CHAIN, 100.0)])
    assert row['image_fps'] == 100.0 and row['latency_ms'] == 10.0 and r['checked'] and r['tests'][0]['device'] == 'gpu.0'


def test_an_effect_that_differs_from_the_cpu_does_not_check():
    r, row = measure([one('blur', None), one(image.CHAIN, 100.0)])
    assert not r['checked'] and row['image_fps'] == 100.0
