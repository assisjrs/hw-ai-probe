"""the OpenVINO measuring script without OpenVINO installed: the runtime is a double, and only the functions that read the
compiled model and the windows are tested"""
import importlib.util, os, sys, types
import pytest
from hw_ai_probe import ai


class _V:
    def __init__(self, v): self.v = v
    def astype(self, _): return self.v


class _Op:
    def __init__(self, **info): self.info = {k: _V(v) for k, v in info.items()}
    def get_rt_info(self): return self.info


class _Compiled:
    def __init__(self, ops=None): self.ops = ops
    def get_runtime_model(self):
        if self.ops is None: raise RuntimeError('not supported on this device')
        return types.SimpleNamespace(get_ordered_ops=lambda: self.ops)


@pytest.fixture(scope='module')
def mod():
    pytest.importorskip('numpy')                       # the script does real math with NumPy (the CI installs it)
    fake = types.ModuleType('openvino'); fake.opset13 = types.ModuleType('openvino.opset13')
    before = {k: sys.modules.get(k) for k in ('openvino', 'openvino.opset13')}
    sys.modules.update({'openvino': fake, 'openvino.opset13': fake.opset13})
    try:
        filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_openvino.py')
        spec = importlib.util.spec_from_file_location('_measure_openvino_test', filepath); m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m); yield m
    finally:
        for k, v in before.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_execution_precision_comes_from_the_main_operation(mod):
    cm = _Compiled([_Op(layerType='Input', runtimePrecision='f32'), _Op(layerType='FullyConnected', runtimePrecision='u8')])
    assert mod._execution(cm) == 'int8'
    assert mod._execution(_Compiled(None)) is None                         # the NPU does not expose the compiled model


def test_the_requested_precision_uses_the_same_names_as_the_execution_one(mod):
    """when the runtime does not report the execution precision (the NPU), runs_as falls back to the precision hint; it came out
    as the raw OpenVINO name ('f16') while every other row said 'fp16'"""
    hint = lambda name: types.SimpleNamespace(get_property=lambda key: types.SimpleNamespace(get_type_name=lambda: name))
    assert mod._precision(hint('f16')) == 'fp16' and mod._precision(hint('f32')) == 'fp32'
    assert mod._precision(types.SimpleNamespace(get_property=lambda key: 1 / 0)) is None   # no hint: unknown


def test_int4_weights_count_only_when_the_runtime_shows_they_stayed_int4(mod):
    """int4 used to record the precision of the operation and stayed checked even if the runtime unpacked the weights (the bandwidth would
    count half a byte per weight). Seen on the CPU: the weights constant comes out 'i4'; on the Arc the compiled model does not show the constants"""
    cpu = _Compiled([_Op(layerType='Const', runtimePrecision='i4'), _Op(layerType='FullyConnected', runtimePrecision='i4')])
    unpacked = _Compiled([_Op(layerType='Const', runtimePrecision='f16'), _Op(layerType='FullyConnected', runtimePrecision='f16')])
    gpu = _Compiled([_Op(layerType='Reorder', runtimePrecision='f32'), _Op(layerType='FullyConnected', runtimePrecision='f16')])
    assert mod._int4_weights(cpu) is True
    assert mod._int4_weights(unpacked) is False                         # does not count
    assert mod._int4_weights(gpu) is None and mod._int4_weights(_Compiled(None)) is None   # cannot be known: the note stays


def test_median_of_the_windows(mod):
    assert mod._median([3.0, 1.0, 2.0]) == 2.0 and mod.TIME_WINDOWS == 3


def test_check_sum_is_done_one_axis_at_a_time(mod):
    """on the NPU, summing the 65,536 attention elements in one step gave infinity (the attention itself checked, with 0.06% error):
    the check sums one axis at a time, from the last to the first, and the result is the same"""
    calls = []
    fake = types.SimpleNamespace(reduce_sum=lambda y, axis_value, keep: calls.append(list(axis_value.v)) or f'sum({y})',
                                  constant=lambda arr: _V(list(arr)))
    assert mod._sum(fake, 'y', [2, 3]) == 'sum(sum(y))' and calls == [[3], [2]]


class _Request:
    def __init__(self, answer): self.answer = answer
    def infer(self, inputs): return [self.answer(inputs[0])]


class _Measured(_Compiled):
    """a compiled model whose inference answers with 'answer(input)'; it does not show its operations (like the NPU)"""
    def __init__(self, answer): super().__init__(None); self.answer = answer
    def create_infer_request(self): return _Request(self.answer)


def _fake_runtime(monkeypatch, mod, answer):
    """OpenVINO replaced by a double: the constants keep the NumPy array (no copy), the compiled model answers with 'answer';
    returns what was given to ov.Tensor (the packed int4 weights)"""
    tensors = []
    ops = types.SimpleNamespace(constant=lambda value, *a, **k: value, convert=lambda x, t: x, multiply=lambda a, b: a,
                                parameter=lambda *a, **k: None, matmul=lambda *a: None)
    runtime = types.SimpleNamespace(Tensor=lambda arr, shape, kind: tensors.append(arr) or arr, Model=lambda *a, **k: None,
                                    Type=types.SimpleNamespace(i4='i4', f16='f16', f32='f32'))
    monkeypatch.setattr(mod, 'op', ops); monkeypatch.setattr(mod, 'ov', runtime)
    core = types.SimpleNamespace(compile_model=lambda *a, **k: _Measured(answer))
    return core, tensors


def _peak_mb(f):
    import tracemalloc                                 # NumPy reports its arrays to tracemalloc
    tracemalloc.start()
    try: f(); return tracemalloc.get_traced_memory()[1] / 2 ** 20
    finally: tracemalloc.stop()


def test_the_int4_test_needs_little_more_ram_than_its_weights(mod, monkeypatch):
    """the int4 reference used to unpack the whole matrix to float32 twice (18x the size of the weights): with 1024 MB of weights
    (the size picked on a CPU with a 504 MB L3) the measurement passed 13 GB and the system killed it for lack of memory. The weights
    and the reference are built in blocks of rows: the peak stays near the size of the packed weights"""
    np = pytest.importorskip('numpy')
    core, _ = _fake_runtime(monkeypatch, mod, lambda v: np.zeros((1, 128), dtype=np.float32))
    mb = 1                                                                 # 1 MB of int4 weights: 128 x 16384
    rng = np.random.default_rng(0)           # before measuring: its first use imports numpy.random (~4 MB), which is not the test's
    peak = _peak_mb(lambda: mod._int4(core, 'CPU', rng, 0.01, {'tests': [], 'check': []}, mb))
    assert peak <= 3 * mb, f'{peak:.1f} MB of RAM for {mb} MB of int4 weights'


def _int4_runtime(monkeypatch, mod, factor=1):
    """a runtime that computes the int4 product from what it was given (unpacks the int4, scales, multiplies), times 'factor':
    1 is the right answer. Returns the core and what was built (the packed weights in 'tensors', the scales in 'scale')"""
    np = pytest.importorskip('numpy'); built = {}
    def runtime_answer(v):
        p = built['tensors'][0]; low = (p & 0x0F).astype(np.int8); high = (p >> 4).astype(np.int8)
        low[low > 7] -= 16; high[high > 7] -= 16
        w = np.empty((p.shape[0], p.shape[1] * 2), dtype=np.float32); w[:, 0::2] = low; w[:, 1::2] = high
        return factor * (v @ (w * built['scale']).T)
    core, built['tensors'] = _fake_runtime(monkeypatch, mod, runtime_answer)
    monkeypatch.setattr(mod.op, 'multiply', lambda a, b: built.setdefault('scale', b.astype(np.float32)) is not None and a)
    return core, built


def test_the_int4_reference_matches_the_packed_weights(mod, monkeypatch):
    """the reference built in blocks is the same product the runtime computes from the packed weights and the scales: a runtime
    that answers it exactly checks (and a wrong answer does not)"""
    np = pytest.importorskip('numpy')
    def int4_checked(factor):
        core, _ = _int4_runtime(monkeypatch, mod, factor)
        out = {'tests': [], 'check': []}
        mod._int4(core, 'CPU', np.random.default_rng(0), 0.01, out, 1)
        return out['tests'][0]['checked']
    assert int4_checked(1) is True
    assert int4_checked(2) is False


def test_int4_weights_the_runtime_unpacked_in_ram_are_not_counted(mod, monkeypatch):
    """OpenVINO 2026.5 on a CPU with AMX showed the weights constant in i4, so the test counted half a byte per weight, but the
    compiled model took ~8x the int4 weights in RAM (512 MB of weights: the process went from 0.6 to 4.7 GB): the weights it reads
    are not int4. A compiled model that takes more than INT4_RAM_FACTOR times the weights does not count; near the size of the
    weights (an i7-4500U: +270 MB for 256 MB) it does"""
    np = pytest.importorskip('numpy')
    def int4_test(growth_mb):
        core, _ = _int4_runtime(monkeypatch, mod)
        compiled = core.compile_model(); ram = {'mb': 600}                  # it answers right and shows the weights in i4
        compiled.ops = [_Op(layerType='Const', runtimePrecision='i4'), _Op(layerType='FullyConnected', runtimePrecision='i4')]
        core.compile_model = lambda *a, **k: ram.update(mb=ram['mb'] + growth_mb) or compiled
        monkeypatch.setattr(mod, '_rss_mb', lambda: ram['mb'])
        out = {'tests': [], 'check': []}
        mod._int4(core, 'CPU', np.random.default_rng(0), 0.01, out, 1)    # 1 MB of int4 weights
        return out['tests'][0], out['check']
    test, notes = int4_test(8)
    assert test['checked'] is False and test['bandwidth_gb_s'] is None
    assert any('8 MB of RAM for 1 MB of int4 weights' in n for n in notes), notes
    test, _ = int4_test(1)
    assert test['checked'] is True and test['runs_as'] == 'int4'
    monkeypatch.setattr(mod, '_rss_mb', lambda: None)                      # RAM not readable: the compiled model decides, as before
    core, _ = _int4_runtime(monkeypatch, mod)
    out = {'tests': [], 'check': []}; mod._int4(core, 'CPU', np.random.default_rng(0), 0.01, out, 1)
    assert out['tests'][0]['checked'] is True


def _int4_by_precision(monkeypatch, mod, growth_mb, released=True, factor=1):
    """the int4 test (1 MB of weights) on a runtime whose compiled model takes growth_mb[precision asked for] of RAM; 'released': whether that RAM
    comes back when the model is dropped. Returns the test, the notes and the precisions asked for, in order"""
    np = pytest.importorskip('numpy'); core, _ = _int4_runtime(monkeypatch, mod, factor); answer = core.compile_model().answer
    asked, ram = [], {'mb': 600}
    class Compiled(_Measured):
        def __init__(self, grown):
            super().__init__(answer); self.ops = [_Op(layerType='Const', runtimePrecision='i4')]; self.grown = grown; ram['mb'] += grown
        def __del__(self): ram['mb'] -= self.grown if released else 0
    def compile_model(model, dev, config):
        asked.append(config['INFERENCE_PRECISION_HINT']); return Compiled(growth_mb[asked[-1]])
    core.compile_model = compile_model; monkeypatch.setattr(mod, '_rss_mb', lambda: ram['mb'])
    out = {'tests': [], 'check': []}
    mod._int4(core, 'CPU', np.random.default_rng(0), 0.01, out, 1)
    return out['tests'][0], out['check'], asked


def test_int4_weights_unpacked_for_fp16_are_measured_in_fp32(mod, monkeypatch):
    """OpenVINO 2026.5 on a CPU with AVX-512 FP16 unpacks the int4 weights when asked to compute in fp16 (8x their size in RAM) and keeps them
    packed in fp32: the test gave up at the first and such a CPU had no int4 measure"""
    test, notes, asked = _int4_by_precision(monkeypatch, mod, {'f16': 8, 'f32': 1})
    assert asked == ['f16', 'f32']
    assert test['checked'] is True and test['runs_as'] == 'int4' and test['bandwidth_gb_s'] is not None, notes
    assert any('8 MB of RAM for 1 MB of int4 weights' in n and 'fp16' in n for n in notes), notes      # why it was not measured in fp16
    test, _, _ = _int4_by_precision(monkeypatch, mod, {'f16': 8, 'f32': 1}, factor=2)
    assert test['checked'] is False                                        # a wrong answer in fp32 does not count either


def test_int4_weights_kept_packed_in_fp16_are_not_measured_again(mod, monkeypatch):
    """fp32 is only for a runtime that unpacked the weights: the chips that keep them packed go on being measured as before"""
    test, _, asked = _int4_by_precision(monkeypatch, mod, {'f16': 1, 'f32': 1})
    assert asked == ['f16'] and test['checked'] is True


def test_the_fp32_try_does_not_hide_weights_unpacked_again(mod, monkeypatch):
    """if the RAM of the first model did not come back, the second reuses it and seems to take nothing: the RAM is compared with what
    the process held before the first one, so that unpacked weights never count"""
    test, _, asked = _int4_by_precision(monkeypatch, mod, {'f16': 8, 'f32': 0}, released=False)
    assert asked == ['f16', 'f32'] and test['checked'] is False


def test_the_bandwidth_matrix_is_not_copied_on_the_host(mod, monkeypatch):
    """the bandwidth matrix used to be drawn and then scaled into a second array (twice its size in RAM at once)"""
    np = pytest.importorskip('numpy')
    core, _ = _fake_runtime(monkeypatch, mod, lambda v: np.zeros_like(v))
    mb = 2
    k = int((mb * 2 ** 20 / 2) ** 0.5); matrix_mb = k * k * 4 / 2 ** 20  # float32 on the host
    peak = _peak_mb(lambda: mod._bandwidth(core, 'CPU', np.random.default_rng(0), 0.01, [mb], {'tests': [], 'checked': {}, 'check': []}))
    assert peak <= 1.5 * matrix_mb, f'{peak:.1f} MB of RAM for a {matrix_mb:.1f} MB matrix'


def test_a_run_slower_than_the_test_is_itself_the_measure(mod, monkeypatch):
    """on a discrete card through OpenVINO one inference of matmul 4096 took 40 s: the time windows (a warm-up round and one round
    per window, 4 requests each) took 643 s for one test, and the whole measure passed an hour and was killed with no answer. A run
    that already took longer than the whole test is the measure: no windows, no second compile for the latency (ADR-0020)"""
    from test_ai import _fake_clock
    np = pytest.importorskip('numpy')
    monkeypatch.setattr(mod, 'FORMATS', (('matmul 8', ('mm', 8, 8, 8)),)); monkeypatch.setattr(mod, 'FP16_ONLY', ('mm',))
    monkeypatch.setattr(mod, '_model', lambda A, W, compute, axes, int8: A @ W)
    monkeypatch.setattr(mod, 'ov', types.SimpleNamespace())             # no AsyncInferQueue: the time windows must not run
    runs, compiled, advance = [], [], _fake_clock(monkeypatch, mod)
    class Slow(_Compiled):
        def __init__(self, y): super().__init__(None); self.y = y
        def create_infer_request(self):
            def infer(inputs): runs.append(1); advance(0.1); return [self.y.max(1), self.y.sum(1)]
            return types.SimpleNamespace(infer=infer)
    core = types.SimpleNamespace(compile_model=lambda model, dev, config: compiled.append(config) or Slow(model))
    out = {'checked': {}, 'check': []}
    mod._compute(core, 'GPU.1', np.random.default_rng(0), 0.01, out)
    t = out['tests'][0]
    assert t['checked'] and len(runs) == 1 and len(compiled) == 1 and t['latency_ms'] == pytest.approx(100, abs=0.01)
    assert 'fp16 matmul 8: one run took' in out['check'][0] and 'timed by that run' in out['check'][0]


def test_an_int8_test_emulated_in_both_tries_gets_one_note(mod, monkeypatch):
    """int8 is compiled twice (the runtime default, then fp32 output); on an integrated GPU without int8 both ran emulated and the
    check text listed the test twice ('emulated in fp16', then 'emulated in fp32'), while the tests table has one row per test"""
    np = pytest.importorskip('numpy')
    monkeypatch.setattr(mod, 'FORMATS', (('matmul 8', ('mm', 8, 8, 8)),)); monkeypatch.setattr(mod, 'FP16_ONLY', ())
    monkeypatch.setattr(mod, '_model', lambda A, W, compute, axes, int8: A @ W)
    monkeypatch.setattr(mod, '_execution', lambda cm: cm.runs_as)
    monkeypatch.setattr(mod, '_throughput', lambda cm, inputs, seconds: 1.0); monkeypatch.setattr(mod, '_slow', lambda first_s, seconds: False)
    monkeypatch.setattr(mod, '_latency_ms', lambda *a: 1.0)
    class Run(_Compiled):
        def __init__(self, y, runs_as): super().__init__(None); self.y, self.runs_as = y, runs_as
        def create_infer_request(self): return types.SimpleNamespace(infer=lambda inputs: [self.y.max(1), self.y.sum(1)])
    hint = lambda config: {'f16': 'fp16', 'f32': 'fp32'}.get(config.get('INFERENCE_PRECISION_HINT'), 'fp16')
    core = types.SimpleNamespace(compile_model=lambda model, dev, config: Run(model, hint(config)))
    out = {'checked': {}, 'check': []}
    mod._compute(core, 'GPU.0', np.random.default_rng(0), 0.01, out)
    notes = [n for n in out['check'][0].split('; ') if n.startswith('int8 matmul 8')]
    assert notes == ['int8 matmul 8: emulated in fp16, then fp32 (not counted)']
    assert [t['runs_as'] for t in out['tests'] if t['precision'] == 'int8'] == ['fp32'] and out['checked']['int8'] is False


def test_past_its_time_limit_the_measure_starts_nothing_and_still_answers(mod, monkeypatch):
    """the plugin killed the script at its timeout and everything measured was lost ('gave no answer'): past the limit the plugin
    gives it, no test starts, each one left out says so, and the answer comes with what was measured"""
    pytest.importorskip('numpy')
    monkeypatch.setattr(mod, 'DEADLINE', None)                          # main sets it; restored after the test
    never = types.SimpleNamespace(compile_model=lambda *a, **k: pytest.fail('nothing may start past the limit'))
    monkeypatch.setattr(mod, 'ov', types.SimpleNamespace(Core=lambda: never))
    out = mod.main('GPU.1', 2.0, [64], budget_s=0)
    assert out['checked'] == {'fp16': False, 'int8': False, 'bandwidth': False}
    assert out['check'].count('left out (the measure reached its 0 s limit)') >= 3


def test_a_very_slow_test_is_not_shown_as_zero_tops(mod):
    """two decimals were enough for 0.03 TOPS, but the 930M through OpenVINO made 0.0034 TOPS on matmul 4096 and came out as 0.0
    TOPS, checked: below 0.1 the TOPS keep two significant digits"""
    assert mod._tops(3.4e9) == 0.0034 and mod._tops(3.0e10) == 0.03 and mod._tops(2.5e11) == 0.25 and mod._tops(1.234e13) == 12.34
    assert mod._tops(0) == 0.0


def test_only_a_run_far_longer_than_the_test_is_timed_alone(mod):
    """a single run of a model compiled for throughput uses part of the CPU (one stream): with --seconds 0.5 the CPU matmul 4096
    (2 s a run) came out 0.07 TOPS by one run against 0.12 in the windows. Only a run longer than SLOW_RUN_FACTOR times the test is
    timed alone; one just above it goes through the windows, which cost a few runs"""
    assert mod.SLOW_RUN_FACTOR == 5
    assert not mod._slow(2.1, 0.5) and not mod._slow(2.1, 2.0) and mod._slow(40.0, 2.0) and mod._slow(10.1, 2.0)


def _runtime_error(reason):
    """an error as OpenVINO writes it: first where in its source the exception went by, then what happened"""
    return RuntimeError(f'Exception from src/inference/src/cpp/core.cpp:117:\nException from src/inference/src/dev/plugin.cpp:54:\n{reason}\n\n')


def _bandwidth_runtime(monkeypatch, mod, refuse, factor=1):
    """a runtime that computes the matrix x vector it is given, times 'factor'; refuse(matrix_first, hint) says which ones it does not
    compile. Returns the core and the (matrix_first, hint) of each compile"""
    np = pytest.importorskip('numpy'); compiled = []
    core, _ = _fake_runtime(monkeypatch, mod, None)
    monkeypatch.setattr(mod.op, 'parameter', lambda *a, **k: 'v')
    monkeypatch.setattr(mod.op, 'matmul', lambda a, b, ta, tb: (a, b, ta, tb)); monkeypatch.setattr(mod.ov, 'Model', lambda out, *a: out[0])
    def compile_model(model, dev, config):
        a, b, ta, tb = model; first, hint = not isinstance(a, str), config['INFERENCE_PRECISION_HINT']
        compiled.append((first, hint))
        if refuse(first, hint): raise _runtime_error('could not create a primitive descriptor for the matmul primitive.')
        turn = lambda m, t: m.T if t else m
        m = _Measured(lambda v: factor * (turn(a, ta) @ v if first else v @ turn(b, tb)))
        m.get_property = lambda key: types.SimpleNamespace(get_type_name=lambda: hint)
        return m
    core.compile_model = compile_model
    return core, compiled


def test_the_bandwidth_is_measured_where_the_runtime_has_no_fp16_matrix_x_vector(mod, monkeypatch):
    """OpenVINO 2026.5 on an ARM64 CPU does not compile matrix x vector in fp16 with the matrix first: every size failed, the chip had
    no bandwidth, no score, and came out not checked. The same product with the vector first, in fp32, is measured there, and its bytes
    are the fp32 ones (4 per value)"""
    np = pytest.importorskip('numpy')
    core, compiled = _bandwidth_runtime(monkeypatch, mod, refuse=lambda first, hint: first and hint == 'f16')
    monkeypatch.setattr(mod, '_slow', lambda first_s, seconds: False); monkeypatch.setattr(mod, '_time_windows', lambda run, seconds: 1000.0)
    out = {'tests': [], 'checked': {}, 'check': []}
    mod._bandwidth(core, 'CPU', np.random.default_rng(0), 0.01, [2], out)
    t = out['tests'][0]
    assert t['checked'] is True and out['checked']['bandwidth'] is True, out['check']
    assert t['runs_as'] == 'fp32' and t['bandwidth_gb_s'] == out['memory_bandwidth_gb_s'] == 4.2     # 1024 x 1024 x 4 bytes x 1000 per s
    assert compiled == [(True, 'f16'), (False, 'f32')]


def test_the_other_matrix_x_vector_is_only_for_a_runtime_that_does_not_compile_the_first(mod, monkeypatch):
    """the second form must not change what is measured on the chips that run the first one, nor give a second chance to a wrong result"""
    np = pytest.importorskip('numpy')
    for factor, checked in ((1, True), (2, False)):
        core, compiled = _bandwidth_runtime(monkeypatch, mod, refuse=lambda first, hint: False, factor=factor)
        out = {'tests': [], 'checked': {}, 'check': []}
        mod._bandwidth(core, 'GPU.0', np.random.default_rng(0), 0.01, [1], out)
        assert compiled == [(True, 'f16')] and out['checked']['bandwidth'] is checked, out['check']


def test_a_runtime_error_says_what_happened_not_where(mod, monkeypatch):
    """the note of a test that failed kept the first line of the error, which in OpenVINO is only a place in its source ('Exception from
    src/inference/src/cpp/core.cpp:117:'): nobody could tell why the bandwidth was missing"""
    np = pytest.importorskip('numpy')
    core, _ = _bandwidth_runtime(monkeypatch, mod, refuse=lambda first, hint: True)
    out = {'tests': [], 'checked': {}, 'check': []}
    mod._bandwidth(core, 'CPU', np.random.default_rng(0), 0.01, [1], out)
    assert out['checked']['bandwidth'] is False
    assert 'failed (could not create a primitive descriptor for the matmul primitive.)' in out['check'][0]
    assert mod._reason(RuntimeError('')) == 'RuntimeError' and mod._reason(ValueError('one line')) == 'one line'
