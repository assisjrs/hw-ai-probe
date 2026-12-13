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
