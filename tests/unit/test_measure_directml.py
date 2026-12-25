"""The DirectML measurement (ONNX Runtime with DmlExecutionProvider): the plugin that starts it and the script that runs in the
runtime's Python. FAKE runtimes here (no card, no ONNX Runtime); the real measurement runs outside the suite."""
import json
import sys
import types

import pytest

from test_ai import _measure_script

ns = types.SimpleNamespace


# ---------------- the plugin ----------------
def _ctx(calls, output='{"checked": {}}', python='py', available_mb=3000):
    return ns(python_for=lambda backend, module, accepts=None: calls.append(('python_for', backend, module, accepts)) and None or python,
              import_module=lambda n: None, cache_mb=lambda: 4.0, memory=lambda: {'memory_mb': 8096, 'memory_available_mb': available_mb},
              run_cmd=lambda cmd, t: calls.append(cmd) or output)


def test_directml_measures_the_adapter_in_the_python_that_has_directml():
    """the measurement runs isolated (-I) in the Python whose ONNX Runtime has DirectML (an onnxruntime without it does not serve),
    with the adapter index of the inventory and the bandwidth sizes that fit in the free RAM"""
    from hw_ai_probe.inventory.backends import directml
    calls = []
    r = directml.measure(_ctx(calls), 1, 2.0)
    _, backend, module, accepts = calls[0]
    assert backend == 'directml' and module == 'onnxruntime'
    assert accepts[1](['DmlExecutionProvider', 'CPUExecutionProvider']) and not accepts[1](['CPUExecutionProvider'])
    cmd = calls[1]
    from hw_ai_probe import ai
    limit = str(ai.measure_limit_s(directml.MEASURE_TIME_S))      # the time limit, so the script answers before the timeout (ADR-0020)
    assert cmd[1] == '-I' and cmd[2].endswith('_measure_directml.py') and cmd[3:] == ['1', '2.0', '256', limit, '-']
    assert r == {'checked': {}}


def test_directml_gives_the_script_the_luid_of_the_adapter():
    """the DXGI order is per process on a hybrid laptop (each program's GPU preference changes it): the inventory (hw.exe) saw the
    GeForce GT 740M as adapter 0 and the measuring Python saw the HD Graphics 4400 as 0, so each GPU came out with the other's numbers.
    The plugin passes the LUID of the adapter, the same in every process, and the script finds its own index"""
    from hw_ai_probe.inventory.backends import directml
    calls = []
    ctx = _ctx(calls); ctx.dxgi = lambda: [{'index': 0, 'luid': '0x00000000_0x0000e7eb'}, {'index': 1, 'luid': '0x00000000_0x0000bf28'}]
    directml.measure(ctx, 0, 2.0)
    assert calls[-1][3] == '0' and calls[-1][-1] == '0x00000000_0x0000e7eb'
    def broken(): raise OSError('no DXGI')
    ctx.dxgi = broken
    directml.measure(ctx, 0, 2.0)
    assert calls[-1][-1] == '-'                                       # no LUID: the script keeps the index


def test_directml_bandwidth_sizes_stay_above_the_largest_gpu_cache():
    """the sizes are first filtered by the CPU cache and the free RAM; a discrete card has its own cache (128 MB of Infinity Cache
    on an RX 6900, 72 MB of L2 on an RTX 4090): a 64 or 128 MB matrix fits in it, checks, and its 'bandwidth' would win. Only sizes
    at least twice the largest GPU cache count; when none fits in the RAM, the largest that fits (ADR-0007)"""
    from hw_ai_probe.inventory.backends import directml
    calls = []
    directml.measure(_ctx(calls, available_mb=6000), 0, 2.0)
    assert calls[-1][5] == '256,512'
    directml.measure(_ctx(calls, available_mb=1500), 0, 2.0)
    assert calls[-1][5] == '128'


def test_directml_without_its_python_or_without_an_adapter_index_does_not_measure():
    """no Python with DirectML: None (the row says what to install); an inventory without DXGI lists DirectML for every GPU with no
    index: there is no adapter to point to, so nothing runs"""
    from hw_ai_probe.inventory.backends import directml
    calls = []
    assert directml.measure(_ctx(calls, python=None), 0, 2.0) is None
    assert directml.measure(_ctx(calls), None, 2.0) is None
    assert [c for c in calls if c[0] != 'python_for'] == []


def test_directml_does_not_start_a_measurement_that_does_not_fit_in_ram():
    """the matrices are built in the host RAM before they go to the card: the same limit as the other runtimes (ADR-0014)"""
    from hw_ai_probe.inventory.backends import directml
    calls = []
    r = directml.measure(_ctx(calls, available_mb=300), 0, 2.0)
    assert [c for c in calls if c[0] != 'python_for'] == []
    assert '64 MB' in r['problem'] and '300 MB' in r['problem'] and 'free' in r['hint']


def test_directml_gives_a_problem_when_the_script_gives_no_answer():
    from hw_ai_probe.inventory.backends import directml
    r = directml.measure(_ctx([], output=''), 0, 2.0)
    assert 'DirectML' in r['problem'] and r['hint']


# ---------------- the script ----------------
class _Options:
    def __init__(self): self.entries = {}
    def add_session_config_entry(self, k, v): self.entries[k] = v


def _fake_ort(sessions):
    def session(model, options, providers): sessions.append((model, options, providers)); return ns(run=lambda *a: None)
    return ns(SessionOptions=_Options, InferenceSession=session, GraphOptimizationLevel=ns(ORT_DISABLE_ALL='disable_all'),
              set_default_logger_severity=lambda level: None)


def _script(monkeypatch, sessions=None):
    onnx = ns(helper=ns(), numpy_helper=ns(), TensorProto=ns(FLOAT=1, FLOAT16=10, INT8=3, INT32=6))
    return _measure_script(monkeypatch, '_measure_directml.py', {'numpy': ns(), 'onnxruntime': _fake_ort(sessions if sessions is not None else []),
                                                                 'onnx': onnx})


def test_a_directml_test_never_falls_back_to_the_cpu(monkeypatch):
    """ONNX Runtime moves the nodes the adapter cannot run (fp16 on a Haswell or Kepler GPU) to the CPU without a word, and the
    'GPU' number was the processor's: every session asks for DirectML on that adapter only and refuses the CPU fallback"""
    sessions = []
    mod = _script(monkeypatch, sessions)
    mod._session(b'model', 1)
    _, options, providers = sessions[0]
    assert providers == [('DmlExecutionProvider', {'device_id': 1})]
    assert options.entries.get('session.disable_cpu_ep_fallback') == '1'


def test_a_directml_test_is_never_computed_ahead_of_time(monkeypatch):
    """the operands are initializers of the model: with the default graph optimizations, ONNX Runtime folds the whole matmul on the
    CPU when it loads the model and each run only returns the stored result (0.48 'TOPS' on a 2013 integrated GPU that does 0.022);
    the sessions run without graph optimizations"""
    sessions = []
    mod = _script(monkeypatch, sessions)
    mod._session(b'model', 0)
    assert sessions[0][1].graph_optimization_level == 'disable_all'


def test_directml_measures_fp16_as_fp32_on_an_adapter_without_fp16(monkeypatch):
    """an adapter without 16-bit shader math (HD Graphics 4400, GT 740M) cannot hold an fp16 session without the CPU: the fp16
    tests run in fp32 and say so (fp16_runs_as fp32), as OpenVINO does on a CPU without fp16; an adapter that runs neither fails"""
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_tiny', lambda precision: precision)
    def no_fp16(model, dev):
        if model == 'fp16': raise RuntimeError('graph nodes that are assigned to the default CPU EP')
    monkeypatch.setattr(mod, '_session', no_fp16)
    fp, note = mod._float_type(0)
    assert fp == 'fp32' and 'assigned to the default CPU EP' in note     # the reason goes to `check`: any failure falls to fp32
    monkeypatch.setattr(mod, '_session', lambda model, dev: None)
    assert mod._float_type(0) == ('fp16', None)
    def nothing(model, dev): raise RuntimeError('no adapter')
    monkeypatch.setattr(mod, '_session', nothing)
    with pytest.raises(RuntimeError): mod._float_type(0)


def test_directml_reports_the_float_type_it_ran(monkeypatch):
    mod = _script(monkeypatch)
    calls = []
    monkeypatch.setattr(mod, '_float_type', lambda dev: calls.append(('float', dev)) or ('fp32', 'no fp16 here'))
    monkeypatch.setattr(mod, '_compute', lambda dev, fp, seconds, out: calls.append(('compute', dev, fp)))
    monkeypatch.setattr(mod, '_bandwidth', lambda dev, fp, seconds, sizes, out: calls.append(('bandwidth', dev, fp, sizes)))
    out = mod.main(1, 0.01, [64])
    assert calls == [('float', 1), ('compute', 1, 'fp32'), ('bandwidth', 1, 'fp32', [64])]
    assert out['precision'] == 'f32' and out['transfer_gb_s'] is None and 'fp16 runs as fp32: no fp16 here' in out['check']
    assert out['int8_runs_as'] is None              # DirectML does not say how it runs int8: not asserted (null), still counted


def test_a_nan_in_the_directml_result_fails_the_check(monkeypatch):
    """a driver that puts NaN in some elements: the GPU max skips NaN, so the row maxima look right while the sums are NaN;
    max(small, nan) in Python is the small one, and the test checked. Any error that is not finite fails"""
    mod = _script(monkeypatch)
    errors = iter([1e-6, float('nan')])
    monkeypatch.setattr(mod, '_error', lambda got, ref: next(errors))
    ok, error, _ = mod._check('fp32')(('max', 'sum'), ('max', 'sum'))
    assert ok is False and error == float('inf')


def test_a_failed_directml_measurement_says_what_to_do(monkeypatch):
    """an invalid adapter index or a broken driver: the answer has the problem and a hint, and the arguments reach main"""
    mod = _script(monkeypatch)
    def broken(dev, seconds, sizes, budget_s=None): raise RuntimeError('Conflicting session configuration')
    monkeypatch.setattr(mod, 'main', broken)
    r = mod.answer(['_measure_directml.py', '7', '2.0', '64,128'])
    assert 'Conflicting session configuration' in r['problem'] and 'get devices' in r['hint']
    monkeypatch.setattr(mod, 'main', lambda dev, seconds, sizes, budget_s=None: {'got': [dev, seconds, sizes, budget_s]})
    assert mod.answer(['_measure_directml.py', '7', '2.0', '64,128']) == {'got': [7, 2.0, [64, 128], None]}
    assert mod.answer(['_measure_directml.py', '7', '2.0', '64,128', '675']) == {'got': [7, 2.0, [64, 128], 675.0]}


def test_the_directml_script_measures_the_adapter_with_that_luid_in_its_own_order(monkeypatch):
    """ONNX Runtime numbers the adapters in the DXGI order of its own process: the script finds the LUID it was given in that order
    and measures that index; without a LUID, or with one this process does not list, the index it was given"""
    mod = _script(monkeypatch)
    here = [{'index': 0, 'luid': '0x00000000_0x0000BF28'}, {'index': 1, 'luid': '0x00000000_0x0000e7eb'}]
    assert mod.adapter_index(0, '0x00000000_0x0000e7eb', here) == 1
    assert mod.adapter_index(1, '0x00000000_0x0000bf28', here) == 0          # the case of the hex digits does not matter
    assert mod.adapter_index(1, '0x00000000_0x00000001', here) == 1 and mod.adapter_index(1, None, here) == 1
    monkeypatch.setattr(mod, '_adapters', lambda: here)
    monkeypatch.setattr(mod, 'main', lambda dev, seconds, sizes, budget_s=None: {'got': dev})
    assert mod.answer(['_measure_directml.py', '0', '2.0', '256', '675', '0x00000000_0x0000e7eb']) == {'got': 1}
    assert mod.answer(['_measure_directml.py', '0', '2.0', '256', '675', '-']) == {'got': 0}
    def broken(): raise OSError('no DXGI')
    monkeypatch.setattr(mod, '_adapters', broken)
    assert mod.answer(['_measure_directml.py', '0', '2.0', '256', '675', '0x00000000_0x0000e7eb']) == {'got': 0}


def test_the_directml_script_reads_dxgi_from_the_inventory_module(monkeypatch):
    """the script runs with -I in another Python, without the package on its path: it loads the inventory's dxgi.py by file (one
    reader of DXGI), and gets a list (empty off Windows)"""
    mod = _script(monkeypatch)
    assert isinstance(mod._adapters(), list)


def test_a_slow_directml_run_is_itself_the_measure(monkeypatch):
    """one matmul 4096 takes ~6 s on a 2013 integrated GPU: a checking run longer than SLOW_RUN_FACTOR times the test time is the
    measure, without the time windows that would repeat it (ADR-0020)"""
    from test_ai import _fake_clock
    mod = _script(monkeypatch)
    def never(*a): raise AssertionError('repeated a run that was already slower than the whole test')
    monkeypatch.setattr(mod, '_throughput', never); monkeypatch.setattr(mod, '_latency_ms', never)
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    advance = _fake_clock(monkeypatch, mod)
    run = lambda: advance(0.05)
    mod._test('matmul 4096', 'fp16', 'fp32', out, best, notes, lambda: (run, 'ref'), lambda y, ref: (True, 0.0, 'ok'), 1e10, 0.001)
    t = out['tests'][0]
    assert t['checked'] and t['throughput_tops'] == 0.2 and abs(t['latency_ms'] - 50) < 0.01      # numpy is a fake here: no approx
    assert any('timed by that run' in n for n in notes)


def test_past_its_time_limit_the_directml_script_starts_no_test(monkeypatch):
    """the plugin kills the script at its timeout and everything measured is lost: past the limit no test starts, the ones left
    are noted and what was measured is answered (ADR-0020)"""
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, 'np', ns(random=ns(default_rng=lambda seed: None)))
    def never(*a): raise AssertionError('started a test past the time limit')
    monkeypatch.setattr(mod, '_case', never); monkeypatch.setattr(mod, '_session', never)
    mod._set_limit(0)
    out = {'checked': {}, 'check': []}
    mod._compute(0, 'fp32', 0.01, out)
    mod._bandwidth(0, 'fp32', 0.01, [256], out)
    assert out['tests'] == [] and out['checked'] == {'fp16': False, 'int8': False, 'bandwidth': False}
    assert out['check'][0].count('left out') == 5 and 'left out' in out['check'][1]
    mod._set_limit(None)


def test_a_directml_result_that_does_not_match_is_neither_timed_nor_counted(monkeypatch):
    """the int8 matmul of DirectML gave a wrong result on both GPUs of a 2013 laptop (every element different): it must not be
    timed, must not count for the chip, and a failure while building (out of memory) is a note, not a crash"""
    mod = _script(monkeypatch)
    def never(*a): raise AssertionError('timed a result that did not check')
    monkeypatch.setattr(mod, '_throughput', never)
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._test('matmul 4096', 'int8', None, out, best, notes, lambda: (lambda: 'y', 'ref'), lambda y, ref: (False, 1.0, 'different'), 1, 0.01)
    mod._test('matmul 4096', 'fp16', 'fp32', out, best, notes, lambda: (lambda: 'y', 'ref'), lambda y, ref: (False, float('nan'), 'nan'), 1, 0.01)
    def out_of_memory(): raise MemoryError('not enough memory')
    mod._test('conv', 'fp16', 'fp32', out, best, notes, out_of_memory, lambda y, ref: (True, 0.0, 'ok'), 1, 0.01)
    assert [(t['error_pct'], t['checked'], t['runs_as']) for t in out['tests']] == [(100.0, False, None), (None, False, 'fp32'), (None, False, 'fp32')]
    assert best == {'fp16': None, 'int8': None} and any('not available' in n for n in notes)


def test_a_directml_result_that_matches_is_timed_and_counts(monkeypatch):
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_throughput', lambda run, seconds: 10.0)
    monkeypatch.setattr(mod, '_latency_ms', lambda run: 100.0)
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._test('matmul 4096', 'fp16', 'fp32', out, best, notes, lambda: (lambda: 'y', 'ref'), lambda y, ref: (True, 0.0001, 'ok'), 2e10, 0.01)
    t = out['tests'][0]
    assert t['checked'] and t['throughput_tops'] == 0.2 and t['latency_ms'] == 100.0 and best['fp16'] == (0.2, 'matmul 4096')


def test_the_int8_reference_runs_on_the_float64_matrix_library(monkeypatch):
    """NumPy has no BLAS for integers: the int64 reference of matmul 4096 ran for over 10 minutes on a 2013 laptop CPU. In float64
    the products and sums of int8 (at most 127² × 4096 ≈ 6.6e7, below 2^53) are exact and run on BLAS"""
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, 'np', ns(float64='f64', int64='i64'))
    class Matrix:
        def __init__(self, dtype=None): self.dtype = dtype
        def astype(self, dtype): return Matrix(dtype)
        def __matmul__(self, other): return ('matmul', self.dtype, other.dtype)
    assert mod._int_reference(Matrix(), Matrix()) == ('matmul', 'f64', 'f64')


def test_the_directml_script_says_which_module_is_missing(monkeypatch):
    """the Python has onnxruntime-directml but not the onnx package that builds the test models: the answer says what to install"""
    monkeypatch.setitem(sys.modules, 'onnx', None)
    mod = _measure_script(monkeypatch, '_measure_directml.py', {'numpy': ns(), 'onnxruntime': _fake_ort([])})
    r = mod.main(0, 0.01, [64])
    assert 'onnx' in r['problem'] and 'pip install' in r['hint']
    json.dumps(r)


def test_a_directml_test_runs_with_the_telemetry_of_onnx_runtime_off(monkeypatch):
    """the Windows builds of ONNX Runtime send telemetry events of their own; some of those builds ignore its
    variable and have only a function: the script calls it before each session (ADR-0023)"""
    sessions, off = [], []
    mod = _script(monkeypatch, sessions)
    mod.ort.disable_telemetry_events = lambda: off.append(len(sessions))
    mod._session(b'model', 0)
    assert off == [0]