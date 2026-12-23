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


# ---------------- the OpenVINO job, with a double of the runtime ----------------
import importlib.util, os, sys, threading

import pytest


@pytest.fixture
def job():
    """the script of the job loaded without OpenVINO: only what does not open the runtime is tested"""
    pytest.importorskip('numpy')
    fake = types.ModuleType('openvino'); fake.opset13 = types.ModuleType('openvino.opset13')
    before = {k: sys.modules.get(k) for k in ('openvino', 'openvino.opset13')}
    sys.modules.update({'openvino': fake, 'openvino.opset13': fake.opset13})
    try:
        filepath = os.path.join(os.path.dirname(image.__file__), 'inventory', 'backends', '_image_openvino.py')
        spec = importlib.util.spec_from_file_location('_image_openvino_test', filepath); m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m); yield m
    finally:
        for k, v in before.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_an_effect_that_never_compiles_does_not_take_the_others_with_it(job, monkeypatch):
    """on an NPU the blur did not finish compiling: the job gave no answer at all, and the effects that work were lost with it"""
    stuck = threading.Event()
    class Compiled:
        def create_infer_request(self): return types.SimpleNamespace(infer=lambda inputs: [inputs[0]])
    class Core:
        def compile_model(self, model, dev, config):
            if model is job._blur: stuck.wait(30)
            return Compiled()
    monkeypatch.setattr(job.ov, 'Core', Core, raising=False); monkeypatch.setattr(job, '_model', lambda effect: effect)
    monkeypatch.setattr(job, '_reference', lambda effect, frame: frame); monkeypatch.setattr(job, 'COMPILE_LIMIT_S', 0.05)
    try: r = job.main('NPU', 0.01, 100)
    finally: stuck.set()
    tests = {t['test']: t for t in r['tests']}
    assert not tests['blur']['checked'] and tests['blur']['image_fps'] is None and 'blur: left out (it did not compile in' in r['check']
    assert all(tests[name]['checked'] and tests[name]['image_fps'] > 0 for name in ('sharpen', 'vignette and tint', image.CHAIN))


def test_an_effect_that_fails_to_compile_says_why(job, monkeypatch):
    class Core:
        def compile_model(self, model, dev, config): raise RuntimeError('unsupported layer')
    monkeypatch.setattr(job.ov, 'Core', Core, raising=False); monkeypatch.setattr(job, '_model', lambda effect: effect)
    r = job.main('NPU', 0.01, 100)
    assert not any(t['checked'] for t in r['tests']) and 'blur: failed (unsupported layer)' in r['check']
