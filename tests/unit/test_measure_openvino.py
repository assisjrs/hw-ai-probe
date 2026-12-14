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


def test_the_int4_reference_matches_the_packed_weights(mod, monkeypatch):
    """the reference built in blocks is the same product the runtime computes from the packed weights and the scales: a runtime
    that answers it exactly checks (and a wrong answer does not)"""
    np = pytest.importorskip('numpy')
    def int4_checked(factor):
        built = {}
        def runtime_answer(v):                                             # what the chip computes: unpack the int4, scale, multiply
            p = built['tensors'][0]; low = (p & 0x0F).astype(np.int8); high = (p >> 4).astype(np.int8)
            low[low > 7] -= 16; high[high > 7] -= 16
            w = np.empty((p.shape[0], p.shape[1] * 2), dtype=np.float32); w[:, 0::2] = low; w[:, 1::2] = high
            return factor * (v @ (w * built['scale']).T)
        core, built['tensors'] = _fake_runtime(monkeypatch, mod, runtime_answer)
        monkeypatch.setattr(mod.op, 'multiply', lambda a, b: built.setdefault('scale', b.astype(np.float32)) is not None and a)
        out = {'tests': [], 'check': []}
        mod._int4(core, 'CPU', np.random.default_rng(0), 0.01, out, 1)
        return out['tests'][0]['checked']
    assert int4_checked(1) is True
    assert int4_checked(2) is False


def test_the_bandwidth_matrix_is_not_copied_on_the_host(mod, monkeypatch):
    """the bandwidth matrix used to be drawn and then scaled into a second array (twice its size in RAM at once)"""
    np = pytest.importorskip('numpy')
    core, _ = _fake_runtime(monkeypatch, mod, lambda v: np.zeros_like(v))
    mb = 2
    k = int((mb * 2 ** 20 / 2) ** 0.5); matrix_mb = k * k * 4 / 2 ** 20  # float32 on the host
    peak = _peak_mb(lambda: mod._bandwidth(core, 'CPU', np.random.default_rng(0), 0.01, [mb], {'tests': [], 'checked': {}, 'check': []}))
    assert peak <= 1.5 * matrix_mb, f'{peak:.1f} MB of RAM for a {matrix_mb:.1f} MB matrix'
