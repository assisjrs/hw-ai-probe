"""The AI capability of each chip, declared (the runtime catalog
or the hardware computation) and measured (matrix multiplication in int8 and fp16 and matrix x vector for bandwidth, checked
against the CPU), and the score against a fixed reference. FAKE data here; the real measurement runs outside the suite (it heats the chips)."""
import json
import types

import pytest

from hw_ai_probe import contract, ai
from hw_ai_probe.inventory import common


def _inventory():
    cpu = common.new_device('cpu', id='cpu.0', name='Fake CPU', instructions=['sse', 'avx2', 'fma', 'avx_vnni'],
                            raw={'core_count': 16, 'thread_count': 22, 'base_clock_mhz': 3000})
    cpu['backends'] = [{'name': 'openvino', 'device': 'CPU'}]
    rtx = common.new_device('gpu', id='gpu.0', name='Fake Discrete 8G', vendor='NVIDIA', memory_mb=8188)
    rtx['backends'] = [{'name': 'cuda', 'index': 0}, {'name': 'directml', 'index': 1}]
    igpu = common.new_device('gpu', id='gpu.1', name='Fake iGPU', vendor='Intel Corporation', memory_mb=128, shared_memory=True)
    igpu['backends'] = [{'name': 'openvino', 'device': 'GPU.0'}]
    npu = common.new_device('npu', id='npu.0', name='Fake NPU', vendor='Intel')
    npu['backends'] = [{'name': 'openvino', 'device': 'NPU'}]
    return {'devices': [cpu, rtx, igpu, npu], 'memory': {'memory_mb': 32000, 'modules': [
        {'memory_mb': 16000, 'speed_mhz': 7467, 'type': 'LPDDR5'}, {'memory_mb': 16000, 'speed_mhz': 7467, 'type': 'LPDDR5'}]}}


# ---------------- declared ----------------
def test_the_cpu_from_the_instructions_cores_and_clock_computation():
    c = ai.declared_cpu(_inventory()['devices'][0])
    assert c['declared_int8_tops'] == pytest.approx(16 * 3e9 * 128 / 1e12, abs=0.01)        # 256-bit VNNI: 128 ops/cycle/core
    assert c['declared_fp16_tops'] == pytest.approx(16 * 3e9 * 32 / 1e12, abs=0.01)         # AVX2 + FMA: 32 ops/cycle (fp16 becomes fp32)
    without = common.new_device('cpu', id='cpu.0', instructions=['sse'], raw={'thread_count': 4})
    assert ai.declared_cpu(without) == {'declared_int8_tops': None, 'declared_fp16_tops': None}   # without cores and clock: unknown


def test_the_declared_ram_bandwidth_from_the_modules():
    assert ai.ram_bandwidth(_inventory()['memory']) == pytest.approx(2 * 7467e6 * 8 / 1e9, rel=1e-3)   # each module, one 64-bit channel
    assert ai.ram_bandwidth({'memory_mb': 1, 'modules': []}) is None


def test_the_nvidia_card_from_the_driver_computation():
    from hw_ai_probe.inventory.backends import cuda
    attrs = {0: {16: 24, 13: 2010000, 36: 8001000, 37: 128, 75: 8, 76: 9}}
    r = cuda.capability(None, attributes=lambda: attrs)
    assert r == [{'backend': 'cuda', 'index': 0, 'declared_int8_tops': pytest.approx(98.8, abs=0.1),
                  'declared_fp16_tops': pytest.approx(49.4, abs=0.1), 'declared_memory_bandwidth_gb_s': pytest.approx(256.0, abs=0.1),
                  'declared_source': 'driver: SM count × clock × the per-SM dense rate of compute capability 8.9'}]


def test_a_kepler_card_counts_its_fp32_rate_for_fp16():
    """Kepler (3.x: 192 cores per SM, no fp16 arithmetic nor int8 dot product) was missing from the table and came out with no TOPS.
    The driver attributes of a GeForce GT 740M (3.5, 2 SMs at 1032.5 MHz, 900 MHz × 64-bit DDR3), read on that card"""
    from hw_ai_probe.inventory.backends import cuda
    r = cuda.capability(None, attributes=lambda: {0: {16: 2, 13: 1032500, 36: 900000, 37: 64, 75: 3, 76: 5}})[0]
    assert r['declared_fp16_tops'] == pytest.approx(2 * 1.0325e9 * 384 / 1e12, abs=0.01) and r['declared_int8_tops'] is None
    assert r['declared_memory_bandwidth_gb_s'] == pytest.approx(14.4)


def test_a_turing_card_without_tensor_cores_counts_its_core_rate():
    """compute capability 7.5 is also the Turing chips without tensor cores (TU116, TU117: GeForce GTX 16xx, MX450, MX550, T400 to
    T2000). The GeForce MX450 (driver attributes read on the card: 14 SMs at 1575 MHz, 3501 MHz × 64-bit) was declared at the
    tensor-core rate, 45.16 int8 and 22.58 fp16 TOPS, about four times what it can do. Without tensor cores the rate is the cores':
    64 per SM, fp16 at twice fp32 (256 per cycle) and int8 by the 4-way dot product (512). A Turing card with tensor cores keeps them"""
    from hw_ai_probe.inventory.backends import cuda
    mx450 = cuda.capability(None, attributes=lambda: {0: {16: 14, 13: 1575000, 36: 3501000, 37: 64, 75: 7, 76: 5}})[0]
    assert mx450['declared_fp16_tops'] == pytest.approx(14 * 1.575e9 * 256 / 1e12, abs=0.01)          # 5.64
    assert mx450['declared_int8_tops'] == pytest.approx(14 * 1.575e9 * 512 / 1e12, abs=0.01)          # 11.29
    assert mx450['declared_memory_bandwidth_gb_s'] == pytest.approx(56.0) and 'without tensor cores' in mx450['declared_source']
    rtx2060 = cuda.capability(None, attributes=lambda: {0: {16: 30, 13: 1680000, 36: 7001000, 37: 192, 75: 7, 76: 5}})[0]
    assert rtx2060['declared_fp16_tops'] == pytest.approx(30 * 1.68e9 * 1024 / 1e12, abs=0.01) and 'tensor' not in rtx2060['declared_source']


def test_an_nvidia_card_of_unknown_architecture_has_no_tops_but_has_bandwidth():
    from hw_ai_probe.inventory.backends import cuda
    r = cuda.capability(None, attributes=lambda: {0: {16: 100, 13: 2000000, 36: 10000000, 37: 256, 75: 15, 76: 0}})[0]
    assert r['declared_int8_tops'] is None and r['declared_memory_bandwidth_gb_s'] == pytest.approx(640.0)


def test_openvino_from_its_catalog_without_the_zeros():
    from hw_ai_probe.inventory.backends import openvino
    raw_data = [{'device': 'GPU.0', 'gops': {'f16': 9216.0, 'f32': 4608.0, 'i8': 18432.0, 'u8': 18432.0}},
           {'device': 'GPU.1', 'gops': {'f16': 0.0, 'i8': 0.0}}, {'device': 'CPU', 'gops': None}]
    r = openvino.capability_of(raw_data)
    assert r == [{'backend': 'openvino', 'device': 'GPU.0', 'declared_int8_tops': 18.43, 'declared_fp16_tops': 9.22,
                  'declared_memory_bandwidth_gb_s': None, 'declared_source': 'OpenVINO DEVICE_GOPS'}]


def test_declared_merges_the_sources_per_device():
    def plugins():
        return [{'backend': 'cuda', 'index': 0, 'declared_int8_tops': 98.8, 'declared_fp16_tops': 49.4, 'declared_memory_bandwidth_gb_s': 256.0,
                 'declared_source': 'driver'},
                {'backend': 'openvino', 'device': 'GPU.0', 'declared_int8_tops': 18.43, 'declared_fp16_tops': 9.22,
                 'declared_memory_bandwidth_gb_s': None, 'declared_source': 'OpenVINO DEVICE_GOPS'}]
    r = {x['device']: x for x in ai.declared(_inventory(), plugins=plugins)}
    assert r['gpu.0']['declared_int8_tops'] == 98.8 and r['gpu.0']['memory_mb'] == 8188
    assert r['gpu.1']['declared_memory_bandwidth_gb_s'] == pytest.approx(119.5, abs=0.1)        # integrated: the RAM bandwidth
    assert r['gpu.1']['memory_mb'] == 16000                                                      # integrated: half of the RAM
    assert r['npu.0']['declared_int8_tops'] is None and r['npu.0']['memory_mb'] == 16000
    assert r['cpu.0']['memory_mb'] == 32000 and r['cpu.0']['declared_int8_tops'] == pytest.approx(6.14, abs=0.01)
    assert all(contract.validate(x, 'capability_row') == [] for x in r.values())


def test_the_source_says_when_the_bandwidth_is_the_system_ram():
    """an integrated GPU or NPU with no plugin entry took the RAM bandwidth but kept declared_source null (a number with no
    source: seen on an Intel HD Graphics 4400 with no runtime); with a plugin entry for the TOPS, the source covered only the TOPS"""
    r = {x['device']: x for x in ai.declared(_inventory(), plugins=lambda: [
        {'backend': 'openvino', 'device': 'GPU.0', 'declared_int8_tops': 18.43, 'declared_fp16_tops': 9.22,
         'declared_memory_bandwidth_gb_s': None, 'declared_source': 'OpenVINO DEVICE_GOPS'}])}
    assert r['npu.0']['declared_memory_bandwidth_gb_s'] and r['npu.0']['declared_source'] == ai.RAM_BANDWIDTH_SOURCE
    assert r['gpu.1']['declared_source'] == f'OpenVINO DEVICE_GOPS; {ai.RAM_BANDWIDTH_SOURCE}'
    assert r['cpu.0']['declared_source'].endswith(f'; {ai.RAM_BANDWIDTH_SOURCE}')
    assert r['gpu.0']['declared_source'] is None and r['gpu.0']['declared_memory_bandwidth_gb_s'] is None   # discrete, no entry: nothing declared


def test_declared_without_a_context_still_asks_the_runtimes(monkeypatch):
    """without ctx, a plugin that needs one (OpenVINO) reported nothing: the declared TOPS of the integrated GPU and of the NPU came
    out as None, with no error, for whoever called ai.declared(inventory) from Python. A given context is used as it is"""
    class FakeCtx: pass
    received = []

    def capability(ctx):
        received.append(ctx)
        return [{'backend': 'openvino', 'device': 'NPU', 'declared_int8_tops': 11.5, 'declared_fp16_tops': 5.7,
                 'declared_memory_bandwidth_gb_s': None, 'declared_source': 'fake'}] if ctx else []
    monkeypatch.setattr(ai._backends, 'discover', lambda: [('fake', types.SimpleNamespace(capability=capability))])
    monkeypatch.setattr(common, 'Ctx', FakeCtx)
    r = {x['device']: x for x in ai.declared(_inventory())}
    assert r['npu.0']['declared_int8_tops'] == 11.5 and isinstance(received[0], FakeCtx)
    mine = object(); ai.declared(_inventory(), ctx=mine)
    assert received[1] is mine


def test_measure_without_a_context_gives_one_to_the_runtimes(monkeypatch):
    """ai.measure(inventory) without ctx stopped with an AttributeError: the runtime that measures uses the context to find its
    Python. The declared values and the measurement get the same one, and a given context is used as it is"""
    class FakeCtx: pass
    received = []
    monkeypatch.setattr(ai._backends, 'discover', lambda: [('fake', types.SimpleNamespace(capability=lambda c: received.append(c)))])
    monkeypatch.setattr(common, 'Ctx', FakeCtx)

    def run(**k):
        received.clear()
        ai.measure(_inventory(), devices=['npu.0'], meters={'openvino': lambda c, t, s: received.append(c)}, measure_hints={},
                   power_source_fn=lambda: None, power_profile_fn=lambda: None, temperatures_fn=lambda: [], **k)
        return received
    declared_ctx, measure_ctx = run()
    assert isinstance(measure_ctx, FakeCtx) and declared_ctx is measure_ctx
    mine = object()
    assert run(ctx=mine) == [mine, mine]


# ---------------- score ----------------
def test_the_reference_is_worth_1000_and_the_score_grows_without_a_cap():
    ref = ai.REFERENCE
    base = {'int8_tops': ref['compute_tops'], 'fp16_tops': ref['compute_tops'], 'memory_bandwidth_gb_s': ref['memory_bandwidth_gb_s'],
            'memory_mb': ref['memory_mb']}
    assert ai.chip_score(base) == 1000
    double = {k: v * 2 for k, v in base.items()}
    assert ai.chip_score(double) == 2000                                                         # future machine: goes past 1000
    half = {k: v / 8 for k, v in base.items()}
    assert ai.chip_score(half) == 125                                                         # old machine: below 1000


def test_the_score_uses_the_precision_that_was_checked_and_vanishes_without_a_measurement():
    ref = ai.REFERENCE
    fp16_only = {'int8_tops': None, 'fp16_tops': ref['compute_tops'], 'memory_bandwidth_gb_s': ref['memory_bandwidth_gb_s'], 'memory_mb': ref['memory_mb']}
    assert ai.chip_score(fp16_only) == 1000
    assert ai.chip_score({**fp16_only, 'fp16_tops': None}) is None
    assert ai.chip_score({**fp16_only, 'memory_bandwidth_gb_s': None}) is None


def test_the_machine_score_is_the_best_chip_and_the_sum():
    m = ai.machine_score([{'device': 'cpu.0', 'score': 300}, {'device': 'gpu.0', 'score': 2500}, {'device': 'npu.0', 'score': None}])
    assert {k: m[k] for k in ('best_score', 'best_device', 'total_score')} == {'best_score': 2500, 'best_device': 'gpu.0', 'total_score': 2800}


# ---------------- measured (fake plugins) ----------------
def _meter(values):
    return lambda ctx, target, seconds: values.get(('openvino', target))


def test_a_measurement_that_failed_the_check_does_not_count():
    inv = _inventory()
    measures = {('openvino', 'GPU.0'): {'int8_tops': 1.8, 'fp16_tops': 3.2, 'memory_bandwidth_gb_s': 88.0, 'transfer_gb_s': None,
                                       'compile_s': 3.0, 'startup_s': 4.0, 'release_s': 0.2, 'memory_released': None, 'precision': 'f16', 'checked': {'int8': False, 'fp16': True, 'bandwidth': True},
                                       'check': 'int8: result off by 100% (inf)'}}
    r = ai.measure(inv, None, ['gpu.1'], meters={'openvino': _meter(measures)}, declared_from=lambda inv: [])
    g = r['devices'][0]
    assert g['int8_tops'] is None and g['fp16_tops'] == 3.2 and g['checked'] is False and 'int8' in g['check']
    assert g['score'] == ai.chip_score(g) and g['score'] is not None


def test_without_a_measuring_runtime_the_row_says_what_to_do():
    inv = _inventory(); inv['devices'][3]['backends'] = []
    r = ai.measure(inv, None, ['npu.0'], meters={}, declared_from=lambda inv: [])
    n = r['devices'][0]
    assert n['score'] is None and n['checked'] is False and n['problem'] and n['hint']


def test_a_card_with_two_runtimes_is_measured_by_both_and_keeps_the_one_that_measures():
    inv = _inventory()
    calls = []
    def cuda(ctx, target, s): calls.append(('cuda', target)); return {'int8_tops': 21.0, 'fp16_tops': 24.0, 'memory_bandwidth_gb_s': 247.0,
                                                                  'transfer_gb_s': 12.0, 'compile_s': 0.5, 'startup_s': 3.0,
                                                                  'release_s': 0.1, 'memory_released': True, 'precision': 'f16',
                                                                  'checked': {'int8': True, 'fp16': True, 'bandwidth': True}, 'check': 'ok'}
    def dml(ctx, target, s): calls.append(('directml', target)); return None
    r = ai.measure(inv, None, ['gpu.0'], meters={'cuda': cuda, 'directml': dml}, declared_from=lambda inv: [])
    assert calls == [('cuda', 0), ('directml', 1)] and r['devices'][0]['backend'] == 'cuda' and r['devices'][0]['checked'] is True


def test_the_ai_benchmark_output_follows_the_contract():
    inv = _inventory()
    ok = {'int8_tops': 2.0, 'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 60.0, 'transfer_gb_s': None, 'compile_s': 0.2, 'startup_s': 1.0,
          'release_s': 0.1, 'memory_released': None, 'precision': 'f32',
          'checked': {'int8': True, 'fp16': True, 'bandwidth': True}, 'check': 'ok'}
    r = ai.measure(inv, None, None, meters={'openvino': lambda c, a, s: ok if a == 'CPU' else None}, declared_from=lambda inv: [])
    assert contract.validate(r, 'run benchmark ai') == []
    assert r['reference'] == ai.REFERENCE and {'best_score', 'best_device', 'total_score', 'total_int8_tops'} <= set(r['machine'])
    json.dumps(r)


# ---------------- the commands ----------------
def test_get_capability_and_run_benchmark_ai_in_the_console(monkeypatch, capsys, tmp_path):
    from hw_ai_probe import __main__ as main
    inv = _inventory()
    monkeypatch.setattr(ai, 'plugin_capabilities', lambda ctx=None: [])
    ok = {'int8_tops': 2.0, 'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 60.0, 'transfer_gb_s': None, 'compile_s': 0.2, 'startup_s': 1.0,
          'release_s': 0.1, 'memory_released': None, 'precision': 'f32', 'checked': {'int8': True, 'fp16': True, 'bandwidth': True}, 'check': 'ok'}
    monkeypatch.setattr(ai, 'plugin_meters', lambda: {'openvino': lambda c, a, s: ok if a == 'CPU' else None})
    con = main.console(collect=lambda: inv)
    assert con.run(['get', 'capability', '-o', 'json']) == 0
    rows = json.loads(capsys.readouterr().out); assert contract.validate(rows, 'get capability') == []
    target = tmp_path / 'ai.json'
    assert con.run(['run', 'benchmark', 'ai', 'cpu.0', '--seconds', '1', '--file', str(target)]) == 0
    screen = capsys.readouterr().out
    assert 'SCORE' in screen and 'best_score' in screen and 'cpu.0' in screen                          # the chip table inside the summary
    written_file = json.loads(target.read_text(encoding='utf-8'))
    assert contract.validate(written_file, 'run benchmark ai') == [] and [d['device'] for d in written_file['devices']] == ['cpu.0']
    assert con.run(['run', 'benchmark', 'ai', 'gpu.9']) == 2                                     # a device that does not exist
    assert con.run(['run', 'benchmark', 'ai', '--seconds', 'x']) == 2
    capsys.readouterr()
    assert con.run(['explain', 'capability', '-o', 'json']) == 0 and 'declared_int8_tops' in capsys.readouterr().out


def test_the_measurement_scripts_run_isolated_from_the_plugins_folder():
    """the script lives next to the openvino.py plugin: without -I, 'import openvino' picked up the plugin, and the real measurement failed silently"""
    from hw_ai_probe.inventory.backends import cuda, openvino
    calls = []
    ctx = type('C', (), {'python_for': lambda self, *a, **k: 'py', 'import_module': lambda self, n: None,
                         'run_cmd': lambda self, cmd, t: calls.append(cmd) or '{"problem": "x"}'})()
    openvino.measure(ctx, 'CPU', 1); cuda.measure(ctx, 0, 1)
    assert all(c[1] == '-I' for c in calls) and len(calls) == 2


def _cuda_measure_with(answer):
    from hw_ai_probe.inventory.backends import cuda
    import json
    ctx = type('C', (), {'python_for': lambda self, *a, **k: 'py', 'run_cmd': lambda self, cmd, t: json.dumps(answer)})()
    return cuda.measure(ctx, 0, 1)


def test_cuda_fp16_on_a_chip_without_fp16_math_runs_as_fp32():
    """compute capability 5.0 has no fp16 arithmetic (from 5.3 on, cuda.MIN_PRECISION): the card measured the fp32 rate while every
    output said fp16 ran as fp16, against the inventory's 'precisions: fp32'. The script reports the capability; the plugin decides"""
    tests = [{'test': 'matmul 4096', 'precision': 'fp16', 'runs_as': 'fp16', 'checked': True},
             {'test': 'matrix x vector 128 MB', 'precision': 'fp16', 'runs_as': 'fp16', 'checked': True},
             {'test': 'matmul 4096', 'precision': 'int8', 'runs_as': None, 'checked': False}]
    m = _cuda_measure_with({'precision': 'f16', 'compute_capability': [5, 0], 'tests': tests, 'checked': {'fp16': True}})
    assert m['precision'] == 'f32' and [t['runs_as'] for t in m['tests']] == ['fp32', 'fp32', None] and 'compute_capability' not in m
    r = ai.measure(_inventory(), None, ['cpu.0'], meters={'openvino': lambda c, a, s: {**_m(2.0, 0.6, 60.0, []), 'precision': m['precision']}},
                   declared_from=lambda inv: [])
    assert r['devices'][0]['fp16_runs_as'] == 'fp32'
    native = _cuda_measure_with({'precision': 'f16', 'compute_capability': [7, 5], 'tests': [dict(tests[0])]})
    assert native['precision'] == 'f16' and native['tests'][0]['runs_as'] == 'fp16'


def _fake_torch_cuda_script(monkeypatch, **cuda):
    """the CUDA script with a fake torch: these tests run without PyTorch, so in the CI too"""
    import types
    ns = types.SimpleNamespace
    torch = {'cuda': ns(synchronize=lambda: None, empty_cache=lambda: None, **cuda), 'nn': ns(functional=ns()), 'float16': None}
    return _measure_script(monkeypatch, '_measure_cuda.py', {'torch': torch, 'torch.nn': torch['nn'], 'torch.nn.functional': ns()})


def test_a_cuda_test_that_did_not_run_says_no_execution_precision(monkeypatch):
    """cuBLAS refused int8 on a 5.0 card (CUBLAS_STATUS_NOT_SUPPORTED): the row had no result but still said runs_as int8. A test that
    ran and checked before a later step failed did run: it keeps its precision"""
    mod = _fake_torch_cuda_script(monkeypatch)
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    def refused(*a): raise RuntimeError('CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul')
    mod._test('matmul 4096', 'int8', out, best, notes, lambda: (1, 2), refused, 1, lambda c, a, b: (True, 0.0, 'ok'), 0.01)
    assert out['tests'][0]['runs_as'] is None and out['tests'][0]['checked'] is False and 'not available' in notes[0]
    monkeypatch.setattr(mod, '_throughput', lambda f, s: (_ for _ in ()).throw(RuntimeError('out of memory')))
    monkeypatch.setattr(mod, '_slow', lambda first_s, seconds: False)
    mod._test('matmul 8192', 'fp16', out, best, notes, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (True, 0.001, 'ok'), 0.01)
    assert out['tests'][1]['runs_as'] == 'fp16' and out['tests'][1]['error_pct'] == 0.1


def test_a_cuda_bandwidth_size_that_did_not_run_says_no_execution_precision(monkeypatch):
    """a bandwidth size that ran out of memory kept runs_as fp16, the same defect as the compute tests"""
    import types
    def no_memory(*a, **k): raise RuntimeError('CUDA out of memory')
    mod = _fake_torch_cuda_script(monkeypatch, get_device_properties=lambda i: types.SimpleNamespace(L2_cache_size=2 ** 20))
    monkeypatch.setattr(mod, 'torch', types.SimpleNamespace(**{**vars(mod.torch), 'randn': no_memory}))
    out = {'tests': [], 'checked': {}, 'check': []}
    mod._bandwidth('cuda:0', None, 0.01, [64], out, 0)
    assert out['tests'][0]['runs_as'] is None and out['checked']['bandwidth'] is False


def test_the_readme_states_the_same_reference_as_the_code():
    """the reference lives in the code (REFERENCE); the README describes it: a number changed on one side only breaks here"""
    import os
    text = open(os.path.join(os.path.dirname(__file__), '..', '..', 'README.md'), encoding='utf-8').read()
    r = ai.REFERENCE
    assert f"{r['compute_tops']:g} TOPS, {r['memory_bandwidth_gb_s']:g} GB/s, {r['memory_mb'] // 1024} GB" in text
    assert f"{r['score']} × ∛(computação/{r['compute_tops']:g} TOPS × banda/{r['memory_bandwidth_gb_s']:g} GB/s × memória/{r['memory_mb'] // 1024} GB)" in text


# ---------------- score and output format validations ----------------
def test_a_test_that_did_not_run_does_not_leave_the_row_checked():
    """int8 did not compile: the script records checked['int8']=False and no number; the row cannot come out checked=True"""
    fp16_only = {'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 60.0, 'checked': {'int8': False, 'fp16': True, 'bandwidth': True}, 'check': 'int8: x'}
    r = ai.measure(_inventory(), None, ['cpu.0'], meters={'openvino': lambda c, a, s: fp16_only}, declared_from=lambda inv: [])
    assert r['devices'][0]['checked'] is False and r['checked'] is False
    empty_checks = {'checked': {}, 'check': ''}
    r = ai.measure(_inventory(), None, ['cpu.0'], meters={'openvino': lambda c, a, s: empty_checks}, declared_from=lambda inv: [])
    assert r['devices'][0]['checked'] is False and r['checked'] is False


def test_nvidia_numbers_the_cards_by_pci_order_like_nvidia_smi():
    """the driver numbers the fastest first; the inventory (nvidia-smi) numbers by PCI order: without matching them, the measurement went to the other card"""
    from hw_ai_probe.inventory.backends import cuda
    slow = {16: 10, 13: 1000000, 36: 1000000, 37: 64, 75: 8, 76: 6, 50: 0, 33: 1, 34: 0}       # bus 1
    fast = {16: 100, 13: 2000000, 36: 10000000, 37: 256, 75: 8, 76: 9, 50: 0, 33: 2, 34: 0}   # bus 2, but ordinal 0 in the driver
    r = {x['index']: x for x in cuda.capability(None, attributes=lambda: {0: fast, 1: slow})}
    assert r[0]['declared_fp16_tops'] < r[1]['declared_fp16_tops']


def test_on_linux_the_cpu_has_the_base_clock_for_the_computation(tmp_path):
    from test_inv_linux import build_fake_linux, writes
    ctx = build_fake_linux(tmp_path); writes(str(tmp_path), 'sys/devices/system/cpu/cpu0/cpufreq/base_frequency', '2400000\n')
    from hw_ai_probe.inventory import linux
    cpu = linux.collect(ctx)['devices'][0]
    assert cpu['raw']['base_clock_mhz'] == 2400
    ctx2 = build_fake_linux(tmp_path / 'b'); writes(str(tmp_path / 'b'), 'sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq', '3000000\n')
    assert linux.collect(ctx2)['devices'][0]['raw']['base_clock_mhz'] is None        # the maximum (turbo) is not the base: left out


# ---------------- the TOPS of each test and all the chip's runtimes ----------------
def _m(int8, fp16, bw, tests):
    return {'int8_tops': int8, 'fp16_tops': fp16, 'memory_bandwidth_gb_s': bw, 'transfer_gb_s': None, 'compile_s': 0.1, 'startup_s': 1.0,
            'release_s': 0.1, 'memory_released': None, 'precision': 'f16', 'checked': {'int8': True, 'fp16': True, 'bandwidth': True},
            'check': 'ok', 'tests': tests}


def test_every_test_appears_and_the_chip_keeps_the_best_runtime():
    """the chip is measured by every runtime that can measure; it keeps the one with the highest score, and every test of every
    runtime appears"""
    t_cuda = [{'test': 'matmul 4096', 'precision': 'fp16', 'throughput_tops': 24.0, 'error_pct': 0.04, 'checked': True}]
    t_dml = [{'test': 'matmul 4096', 'precision': 'fp16', 'throughput_tops': 9.0, 'error_pct': 0.2, 'checked': True},
            {'test': 'conv3x3 512ch 28x28', 'precision': 'int8', 'throughput_tops': None, 'error_pct': None, 'checked': False}]
    meters = {'cuda': lambda c, a, s: _m(21.0, 24.0, 246.0, t_cuda), 'directml': lambda c, a, s: _m(8.0, 9.0, 200.0, t_dml) if a == 1 else None}
    r = ai.measure(_inventory(), None, ['gpu.0'], meters=meters, declared_from=lambda inv: [])
    g = r['devices'][0]
    assert g['backend'] == 'cuda' and g['fp16_tops'] == 24.0
    assert [(t['device'], t['backend'], t['test'], t['precision']) for t in r['tests']] == [
        ('gpu.0', 'cuda', 'matmul 4096', 'fp16'), ('gpu.0', 'directml', 'matmul 4096', 'fp16'), ('gpu.0', 'directml', 'conv3x3 512ch 28x28', 'int8')]
    assert contract.validate(r, 'run benchmark ai') == []


def test_the_test_table_appears_in_the_report(monkeypatch, capsys):
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'plugin_capabilities', lambda ctx=None: [])
    t = [{'test': 'matmul 4096', 'precision': 'int8', 'throughput_tops': 2.1, 'error_pct': 1.8, 'checked': True}]
    monkeypatch.setattr(ai, 'plugin_meters', lambda: {'openvino': lambda c, a, s: _m(2.1, 0.6, 65.0, t) if a == 'CPU' else None})
    assert main.console(collect=_inventory).run(['run', 'benchmark', 'ai', 'cpu.0']) == 0
    screen = capsys.readouterr().out
    assert 'THROUGHPUT_TOPS' in screen and 'matmul 4096' in screen and 'SCORE' in screen


# ---------------- edge failures of the measurements ----------------
def test_the_fully_checked_runtime_beats_a_partial_one_with_a_higher_score():
    partial = {**_m(None, 30.0, 300.0, []), 'checked': {'int8': False, 'fp16': True, 'bandwidth': True}}
    whole = _m(20.0, 20.0, 240.0, [])
    r = ai.measure(_inventory(), None, ['gpu.0'], meters={'cuda': lambda c, a, s: partial,
                                                       'directml': lambda c, a, s: whole if a == 1 else None},
                 declared_from=lambda inv: [])
    g = r['devices'][0]
    assert g['backend'] == 'directml' and g['checked'] is True


def test_the_other_runtimes_problem_stays_in_the_report():
    r = ai.measure(_inventory(), None, ['gpu.0'], meters={'cuda': lambda c, a, s: {'problem': 'the CUDA measurement failed: out of memory'},
                                                       'directml': lambda c, a, s: _m(1.0, 1.0, 50.0, []) if a == 1 else None},
                 declared_from=lambda inv: [])
    assert r['devices'][0]['backend'] == 'directml' and 'out of memory' in r['devices'][0]['check']


def test_the_precision_used_is_spelled_like_the_tests():
    r = ai.measure(_inventory(), None, ['cpu.0'], meters={'openvino': lambda c, a, s: {**_m(2.0, 0.6, 60.0, []), 'precision': 'f32'}},
                 declared_from=lambda inv: [])
    assert r['devices'][0]['fp16_runs_as'] == 'fp32' and 'precision' not in r['devices'][0]


def test_the_cuda_test_gives_no_zero_error_on_failure_and_releases_without_crashing():
    """a failed int8 used to come out with error_pct 0.0; a non-finite error would break the contract; running out of memory brought the
    script down. Runs without a card: _test only uses the functions it receives"""
    torch = pytest.importorskip('torch')
    import importlib.util, os
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_measure_cuda_test', filepath); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._test('a', 'int8', out, best, notes, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (False, None, 'different'), 0.01)
    mod._test('b', 'fp16', out, best, notes, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (False, float('nan'), 'nan'), 0.01)
    def out_of_memory(): raise RuntimeError('CUDA out of memory')
    mod._test('c', 'fp16', out, best, notes, out_of_memory, lambda a, b: 0, 1, lambda c, a, b: (True, 0.0, 'ok'), 0.01)
    assert [(t['test'], t['error_pct'], t['checked']) for t in out['tests']] == [('a', None, False), ('b', None, False), ('c', None, False)]
    assert any('out of memory' in n for n in notes) and best == {'fp16': None, 'int8': None}


# ---------------- the latency of each test ----------------
def test_the_latency_of_each_test_reaches_the_report():
    """TOPS are throughput (many requests together); latency_ms is a single request, which is what matters for real-time voice
    and the first token of an LLM"""
    t = [{'test': 'matmul 4096', 'precision': 'fp16', 'throughput_tops': 3.1, 'latency_ms': 44.5, 'error_pct': 0.2, 'checked': True}]
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: _m(6.0, 3.1, 44.0, t) if a == 'GPU.0' else None},
                 declared_from=lambda inv: [])
    assert r['tests'][0]['latency_ms'] == 44.5 and contract.validate(r, 'run benchmark ai') == []


def test_the_cuda_test_measures_latency_only_for_what_passed_the_check():
    pytest.importorskip('torch')
    import importlib.util, os
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_measure_cuda_lat', filepath); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.torch.cuda.synchronize = lambda: None                                   # without a card: the fake computation is instantaneous
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._test('ok', 'fp16', out, best, notes, lambda: (1, 2), lambda a, b: 0, 10 ** 9, lambda c, a, b: (True, 0.001, 'ok'), 0.01)
    mod._test('bad', 'fp16', out, best, notes, lambda: (1, 2), lambda a, b: 0, 10 ** 9, lambda c, a, b: (False, 0.5, 'x'), 0.01)
    ok, bad = out['tests']
    assert ok['latency_ms'] is not None and ok['latency_ms'] >= 0 and bad['latency_ms'] is None


# ---------------- the real execution precision ----------------
def test_emulated_int8_does_not_count_and_the_unreported_one_counts_with_a_note():
    """a runtime that ignores quantization and runs 'int8' in fp16 would pass the check; the script reads the real execution precision
    of the compiled model (int8_runs_as): emulated does not count; not reported (the NPU does not open the model) counts"""
    emulated = {**_m(9.0, 3.0, 50.0, []), 'int8_runs_as': 'fp16'}
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: emulated if a == 'GPU.0' else None}, declared_from=lambda inv: [])
    g = r['devices'][0]
    assert g['int8_tops'] is None and g['checked'] is True and 'emulated' in g['check'] and g['int8_runs_as'] == 'fp16'   # ADR-0017
    silent = {**_m(4.7, 2.8, 47.0, []), 'int8_runs_as': None}
    n = ai.measure(_inventory(), None, ['npu.0'], meters={'openvino': lambda c, a, s: silent if a == 'NPU' else None}, declared_from=lambda inv: [])['devices'][0]
    assert n['int8_tops'] == 4.7 and n['checked'] is True and n['int8_runs_as'] is None
    assert contract.validate(r, 'run benchmark ai') == []


def test_cuda_checks_rows_from_start_to_end():
    """checking only the first rows let an error at the end of the result through"""
    pytest.importorskip('torch')
    import importlib.util, os
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_measure_cuda_sample', filepath); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    i = mod._rows(8192)
    assert i[0] == 0 and i[-1] == 8191 and any(3000 < x < 5000 for x in i) and len(i) == mod.SAMPLES
    A = mod.torch.ones(64, 8); B = mod.torch.ones(8, 8); C = A @ B; C[63, 0] = 99                  # an error in the last row
    assert mod._check_mm_fp16(C, A, B)[0] is False


# ---------------- the NVIDIA table and the memory weight ----------------
def test_the_nvidia_table_pascal_and_datacenter_blackwell():
    from hw_ai_probe.inventory.backends import cuda
    pascal = cuda.capability(None, attributes=lambda: {0: {16: 20, 13: 1700000, 36: 5000000, 37: 256, 75: 6, 76: 1}})[0]
    assert pascal['declared_fp16_tops'] == pytest.approx(20 * 1.7e9 * 4 / 1e12, abs=0.05)       # native fp16 of 6.1: 1/64 of fp32
    b200 = cuda.capability(None, attributes=lambda: {0: {16: 148, 13: 1965000, 36: 4000000, 37: 8192, 75: 10, 76: 0}})[0]
    assert b200['declared_fp16_tops'] and b200['declared_int8_tops'] == pytest.approx(2 * b200['declared_fp16_tops'], rel=0.01)


def test_memory_adds_one_point_each_time_it_doubles():
    """the 32 GB limit made 128 GB worth the same as 32. Now
    memory grows slowly: linear up to the reference; above it, 1 point each time it doubles (8 GB = 1, 16 = 2, 32 = 3, 64 = 4, 128 = 5)"""
    assert [ai.memory_axis(gb * 1024) for gb in (4, 8, 16, 32, 64, 128)] == [0.5, 1, 2, 3, 4, 5]
    base = {'int8_tops': 10.0, 'fp16_tops': 10.0, 'memory_bandwidth_gb_s': 100.0}
    points = [ai.chip_score({**base, 'memory_mb': gb * 1024}) for gb in (32, 64, 128)]
    assert points == sorted(points) and len(set(points)) == 3                           # more memory always adds
    assert ai.chip_score({**base, 'memory_mb': 128 * 1024}) < 2 * ai.chip_score({**base, 'memory_mb': 8192})   # but it does not dominate


def test_run_benchmark_ai_file_without_a_path_errors_and_creates_the_folder(monkeypatch, capsys, tmp_path):
    """'--file' without a path used to be silently ignored; a missing folder was not created (scan devices creates it)"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'plugin_capabilities', lambda ctx=None: [])
    monkeypatch.setattr(ai, 'plugin_meters', lambda: {})
    con = main.console(collect=_inventory)
    assert con.run(['run', 'benchmark', 'ai', 'cpu.0', '--file']) == 2
    target = tmp_path / 'new' / 'folder' / 'ai.json'
    assert con.run(['run', 'benchmark', 'ai', 'cpu.0', '--file', str(target)]) == 0 and target.exists()


def test_the_readme_states_the_memory_scale_of_the_code():
    import os
    text = open(os.path.join(os.path.dirname(__file__), '..', '..', 'README.md'), encoding='utf-8').read()
    assert '8 GB = 1, 16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5' in text


def test_the_machine_has_the_measured_and_declared_tops_summed():
    """the output states the total (the sum of the chips, what runs in parallel)"""
    rows = [{'device': 'cpu.0', 'score': 600, 'int8_tops': 2.0, 'fp16_tops': 0.5, 'declared_int8_tops': 3.0, 'declared_fp16_tops': 1.5},
              {'device': 'gpu.0', 'score': 1800, 'int8_tops': 24.0, 'fp16_tops': 24.5, 'declared_int8_tops': 98.8, 'declared_fp16_tops': 49.4},
              {'device': 'npu.0', 'score': None, 'int8_tops': None, 'fp16_tops': None, 'declared_int8_tops': 11.5, 'declared_fp16_tops': None}]
    m = ai.machine_score(rows)
    assert (m['total_int8_tops'], m['total_fp16_tops']) == (26.0, 25.0)
    assert (m['declared_total_int8_tops'], m['declared_total_fp16_tops']) == (113.3, 50.9)


def test_a_chip_without_a_runtime_says_why_in_the_table_and_what_to_install():
    """a CPU without any AI runtime came out of 'run benchmark ai' as a row of '-' with checked False: the reason was only in -o json,
    and its hint sent the reader to the hint of 'get devices', which is empty for a CPU. The table shows problem and hint, and the hint
    names the runtimes that measure that type of chip and how to point the library to one"""
    from hw_ai_probe import commands, console
    cpu = common.new_device('cpu', id='cpu.0', name='Fake CPU')
    r = ai.measure({'devices': [cpu], 'memory': {'memory_mb': 16000}}, None, meters={}, declared_from=lambda inv: [], power_source_fn=lambda: None)
    hint = r['devices'][0]['hint']
    assert 'openvino' in hint and 'cuda' not in hint and 'set backend-python' in hint     # CUDA does not measure a CPU
    shown = console.key_value(r, columns=commands.AI_COLUMNS)
    assert 'no AI runtime that can measure this device' in shown and 'set backend-python' in shown
    llm = {k: v for k, v in r['devices'][0].items() if k.startswith('llm_')}           # its band by memory, without a bandwidth
    assert llm == {'llm_3b_int4_tok_s': None, 'llm_7b_int4_tok_s': None, 'llm_14b_int4_tok_s': None}
    assert contract.validate(r, 'run benchmark ai') == []


# ---------------- bandwidth at several sizes, above the cache ----------------
def test_the_bandwidth_sizes_stay_above_the_cache():
    """depending on the card, 512 MB can be too much or too little, or there may be some cache: several sizes, all of them at least
    twice the largest cache, and the best case counts"""
    assert ai.bandwidth_sizes(24) == [64, 128, 256, 512]                     # a laptop: 24 MB of L3
    assert ai.bandwidth_sizes(96) == [256, 512]                              # a large cache: the small sizes drop out
    assert ai.bandwidth_sizes(768) == [2048]                                 # a server with a huge cache: one size that goes past it
    assert ai.bandwidth_sizes(None) == [64, 128, 256, 512]                   # cache unknown: all of them


def test_the_plugin_passes_the_sizes_to_the_script():
    from hw_ai_probe.inventory.backends import openvino
    calls = []
    ctx = type('C', (), {'python_for': lambda self, *a, **k: 'py', 'import_module': lambda self, n: None, 'cache_mb': lambda self: 24,
                         'run_cmd': lambda self, cmd, t: calls.append(cmd) or '{"problem": "x"}'})()
    openvino.measure(ctx, 'GPU.0', 1)
    assert calls[0][5] == '64,128,256,512'


def test_the_bandwidth_sizes_fit_in_the_free_memory():
    """a CPU with a 504 MB L3 asks for a 1024 MB matrix; the OpenVINO measurement needs about MEASURE_RAM_PER_MB times the size in
    RAM, and with less free memory the system killed it (and could have killed another program). A size that does not fit is not
    measured; with the memory unknown, nothing is dropped"""
    assert ai.bandwidth_sizes(24, available_mb=3000) == [64, 128, 256]       # 512 MB would need ~5 GB
    assert ai.bandwidth_sizes(504, available_mb=15000) == [1024]
    assert ai.bandwidth_sizes(504, available_mb=8000) == []                   # none above the cache fits
    assert ai.bandwidth_sizes(24, available_mb=None) == [64, 128, 256, 512]


def test_the_plugin_does_not_start_a_measurement_that_does_not_fit_in_ram():
    """without a size that fits, the script is not started: the row says why and what to do, instead of 'timeout or crash'"""
    from hw_ai_probe.inventory.backends import openvino
    calls = []
    ctx = types.SimpleNamespace(python_for=lambda *a, **k: 'py', import_module=lambda n: None, cache_mb=lambda: 504.0,
                                memory=lambda: {'memory_mb': 16087, 'memory_available_mb': 8000},
                                run_cmd=lambda cmd, t: calls.append(cmd) or '{}')
    r = openvino.measure(ctx, 'CPU', 1)
    assert calls == []
    assert '1024 MB' in r['problem'] and '8000 MB' in r['problem'] and 'free' in r['hint']
    ctx.memory = lambda: {'memory_mb': 16087, 'memory_available_mb': 15000}
    openvino.measure(ctx, 'CPU', 1)
    assert calls[0][5] == '1024'


def test_each_bandwidth_size_appears_in_the_tests():
    t = [{'test': 'matrix x vector 64 MB', 'precision': 'fp16', 'runs_as': 'fp16', 'throughput_tops': None, 'bandwidth_gb_s': 44.0,
          'latency_ms': None, 'error_pct': 0.3, 'checked': True}]
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: _m(6.0, 3.0, 44.0, t) if a == 'GPU.0' else None},
                 declared_from=lambda inv: [])
    assert r['tests'][0]['bandwidth_gb_s'] == 44.0 and contract.validate(r, 'run benchmark ai') == []


def test_the_cuda_throughput_is_the_median_of_three_windows(monkeypatch):
    """three windows in the same time, the median counts: a passing spike or dip does not decide the number"""
    pytest.importorskip('torch')
    import importlib.util, os
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_measure_cuda_win', filepath); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.torch.cuda.synchronize = lambda: None
    clock = iter([0, 0, 1, 1, 2, 2, 3, 3] + list(range(4, 100)))                   # each window lasts 1 'second'
    monkeypatch.setattr(mod.time, 'perf_counter', lambda: next(clock))
    time_windows = []
    rate = mod._throughput(lambda: time_windows.append(1), 3.0, windows=3)
    assert mod.TIME_WINDOWS == 3 and rate > 0
    assert mod._median([9.0, 1.0, 5.0]) == 5.0 and mod._median([2.0]) == 2.0


def test_the_hybrid_cpu_counts_the_efficient_core_as_half():
    """the declared figure used to multiply all 16 cores by the performance core rate; the efficient core has half the vector width"""
    d = common.new_device('cpu', id='cpu.0', instructions=['avx2', 'fma', 'avx_vnni'],
                          raw={'core_count': 16, 'performance_core_count': 6, 'efficient_core_count': 10, 'base_clock_mhz': 3000})
    c = ai.declared_cpu(d)
    assert c['declared_int8_tops'] == pytest.approx((6 + 10 * ai.EFFICIENT_CORE_FACTOR) * 3e9 * 128 / 1e12, abs=0.01)


def test_the_attention_check_catches_the_wrong_result():
    """the new format (attention) on CUDA is checked against the CPU like the others: the correct one passes, the corrupted one fails"""
    torch = pytest.importorskip('torch')
    import importlib.util, os
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_measure_cuda_att', filepath); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 4, 16, 8, generator=g) for _ in range(3))
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert mod._check_attention(y, q, k, v)[0] is True
    y[-1, 0, 0, 0] += 10                                                              # an error in the last sequence
    assert mod._check_attention(y, q, k, v)[0] is False


# ---------------- the expected tokens/s of an LLM ----------------
def test_the_expected_tokens_per_second_from_bandwidth():
    """generating each token reads all the weights once:
    tokens/s ~ bandwidth / weight size in int4 (half a byte per parameter + 10%); whatever does not fit in the chip memory is null"""
    e = ai.llm_tokens(247.0, 8188)
    assert e['llm_7b_int4_tok_s'] == pytest.approx(247.0 / (7 * 0.5 * 1.1), abs=0.1)
    assert e.get('llm_14b_int4_tok_s') is None and e.get('llm_32b_int4_tok_s') is None   # 8 GB: 14B (7.7 GB) without the 1 GB headroom does not fit
    assert ai.llm_tokens(73.0, 32213).get('llm_70b_int4_tok_s') is None                 # 38.5 GB does not fit in 32 GB
    assert ai.llm_tokens(73.0, 65536)['llm_70b_int4_tok_s'] == pytest.approx(73.0 / 38.5, abs=0.05)
    assert set(ai.llm_tokens(None, 8188).values()) == {None}


def test_the_llm_sizes_go_below_3b_and_above_70b():
    """the sizes were 3B to 70B: a 2 GB card had no size at all, and a machine with hundreds of GB stopped at 70B. The ladder goes from
    0.5B up, by parameter count only (ADR-0021)"""
    assert ai.LLM_SIZES_BILLIONS == (0.5, 1, 1.5, 3, 7, 14, 32, 70, 120, 235, 405, 671)
    assert [ai.llm_key(b) for b in (0.5, 1, 1.5, 70)] == ['llm_0_5b_int4_tok_s', 'llm_1b_int4_tok_s', 'llm_1_5b_int4_tok_s', 'llm_70b_int4_tok_s']


def test_each_chip_gets_the_three_largest_llm_sizes_that_fit():
    """the same five sizes for every chip said nothing about a small chip (all null) or a large one (all of them past its sweet spot):
    each chip gets a band of three, the three largest sizes that fit its memory; with fewer than three that fit, the three smallest
    (the ones that do not fit are null). Keys outside the band are absent (ADR-0021)"""
    band = lambda bw, mb: [k for k in ai.llm_tokens(bw, mb)]
    assert band(5.3, 2048) == ['llm_0_5b_int4_tok_s', 'llm_1b_int4_tok_s', 'llm_1_5b_int4_tok_s']          # a 2 GB card (GT 740M)
    assert band(8.8, 8096) == ['llm_1_5b_int4_tok_s', 'llm_3b_int4_tok_s', 'llm_7b_int4_tok_s']           # 8 GB of RAM
    assert band(900.0, 24564) == ['llm_7b_int4_tok_s', 'llm_14b_int4_tok_s', 'llm_32b_int4_tok_s']        # a 24 GB card
    assert band(800.0, 524288) == ['llm_235b_int4_tok_s', 'llm_405b_int4_tok_s', 'llm_671b_int4_tok_s']   # 512 GB of unified memory
    tiny = ai.llm_tokens(3.0, 1024)                                                   # not even 0.5B fits with the headroom
    assert list(tiny) == ['llm_0_5b_int4_tok_s', 'llm_1b_int4_tok_s', 'llm_1_5b_int4_tok_s'] and set(tiny.values()) == {None}
    assert list(ai.llm_tokens(3.0, None)) == list(tiny)                               # memory unknown: nothing is known to fit
    assert ai.llm_tokens(5.3, 2048)['llm_0_5b_int4_tok_s'] == pytest.approx(5.3 / 0.275, abs=0.1)


def test_the_ai_table_adds_the_llm_columns_of_every_chip_in_size_order():
    """with one band per chip, a fixed column (7B) was empty for a small chip: the table shows the union of the bands of its rows, in
    size order, and no column that no chip has"""
    from hw_ai_probe import commands, console
    rows = [{'device': 'cpu.0', **ai.llm_tokens(8.8, 8096)}, {'device': 'gpu.0', **ai.llm_tokens(5.3, 2048)}]
    header = console.key_value({'devices': rows}, columns=commands.AI_COLUMNS).splitlines()[1].split()
    llm = [c for c in header if c.startswith('LLM_')]
    assert llm == ['LLM_0_5B_INT4_TOK_S', 'LLM_1B_INT4_TOK_S', 'LLM_1_5B_INT4_TOK_S', 'LLM_3B_INT4_TOK_S', 'LLM_7B_INT4_TOK_S']
    assert header[:2] == ['DEVICE', 'NAME'] and header[-1] == 'HINT'


def test_every_llm_size_is_in_the_contract_and_in_explain():
    """a size added to the ladder without its contract field would make the output fail validation"""
    from hw_ai_probe import commands
    row = contract.load()['types']['ai_row']
    for b in ai.LLM_SIZES_BILLIONS:
        assert row[ai.llm_key(b)] == 'num?*' and ai.llm_key(b) in commands.AI_FIELDS


def test_the_chip_uses_the_best_checked_bandwidth_for_the_expectation():
    """the matrix x vector bandwidth or that of the int4 weights, the highest that passed the check (the best case, as elsewhere)"""
    t = [{'test': 'int4 LLM decode 16384x8192 (64 MB of weights)', 'precision': 'int4', 'runs_as': 'int4', 'throughput_tops': 0.26,
          'bandwidth_gb_s': 66.0, 'latency_ms': None, 'error_pct': 0.1, 'checked': True}]
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: _m(6.0, 3.0, 47.0, t) if a == 'GPU.0' else None},
                 declared_from=lambda inv: [])
    g = r['devices'][0]
    assert g['llm_7b_int4_tok_s'] == pytest.approx(66.0 / 3.85, abs=0.1) and contract.validate(r, 'run benchmark ai') == []


def test_the_card_bandwidth_does_not_come_from_the_cpu_cache():
    """the CUDA plugin used to choose the sizes from the CPU cache (a CPU with a huge L3 would force huge matrices on the
    card); the card filters by its own L2, so it receives the whole list"""
    from hw_ai_probe.inventory.backends import cuda
    calls = []
    ctx = types.SimpleNamespace(python_for=lambda *a, **k: 'py', cache_mb=lambda: 600.0,
                                run_cmd=lambda args, t: calls.append(args) or '{"tests": []}')
    cuda.measure(ctx, 0, 1)
    assert calls[0][5] == ','.join(str(t) for t in ai.BANDWIDTH_SIZES_MB)


def _cuda_module(name):
    import importlib.util, os
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location(name, filepath); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_cuda_int8_uses_matrix_b_in_column_order():
    """with B in row order, the card's int8 measured a slow path of the matrix library: on a laptop RTX, 21-24 TOPS
    against 79-82 with B in column order, the layout that Tensor Core int8 expects (the result is the same, exact)"""
    torch = pytest.importorskip('torch')
    mod = _cuda_module('_measure_cuda_layout')
    A, B = mod._mm_int8(torch.Generator().manual_seed(0), 'cpu', 8, 16, 4)
    assert A.is_contiguous() and B.stride() == (1, 16)                     # B (k x n) stored by columns


def test_cuda_bandwidth_check_shows_a_small_l2_as_it_is(monkeypatch):
    """the GeForce MX450 has a 512 KB L2: the check read 'sizes above twice the 0 MB L2' (rounded to whole MB), as if the card
    had no cache. A cache under 1 MB keeps its fraction, and the notes stay apart from it ('L2); matrix...', not 'L2);matrix')"""
    import types
    ns = types.SimpleNamespace
    torch = {'cuda': ns(get_device_properties=lambda card: ns(L2_cache_size=524288), empty_cache=lambda: None), 'nn': ns(functional=ns())}
    mod = _measure_script(monkeypatch, '_measure_cuda.py', {'torch': torch, 'torch.nn': torch['nn'], 'torch.nn.functional': ns()})
    monkeypatch.setattr(mod, '_out_of_time', lambda label, notes: notes.append(f'{label}: left out') or True)
    out = {'tests': [], 'checked': {}, 'check': []}
    mod._bandwidth('cuda:0', None, 0.01, (512,), out, 0)
    assert out['check'] == ['bandwidth best: none (sizes above twice the 0.5 MB L2); matrix x vector 512 MB: left out']
    assert mod._mb_text(4.0) == '4 MB' and mod._mb_text(1.5) == '1.5 MB'


def test_cuda_fp16_also_measures_fp16_accumulation():
    """accumulating in fp16 is the mode the declared figure of consumer cards assumes; with fp32 accumulation throughput halves. The
    measurement tries both modes (each one checked) and the chip keeps the best; the mode goes back to the default afterwards"""
    torch = pytest.importorskip('torch')
    mod = _cuda_module('_measure_cuda_accumulate')
    if not hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'): pytest.skip('PyTorch without the fp16 accumulation mode')
    names = [n for n, _, _ in mod.FP16_MODES]
    assert len(names) == 2 and any('fp16 accumulate' in n for n in names)
    with mod._fp16_mode(True): assert torch.backends.cuda.matmul.allow_fp16_accumulation is True
    assert torch.backends.cuda.matmul.allow_fp16_accumulation is False


def test_the_model_only_fits_with_headroom_for_context_and_runtime():
    """a 14B model in int4 (7.7 GB) 'fit' on an 8 GB card with ~70 MB to spare, which in practice runs out of memory:
    the computation keeps 1 GB for the context, the activations and the runtime"""
    assert ai.MEMORY_HEADROOM_MB == 1024
    assert ai.llm_tokens(247.0, 8188).get('llm_14b_int4_tok_s') is None
    assert ai.llm_tokens(247.0, 8188)['llm_7b_int4_tok_s'] is not None
    assert ai.llm_tokens(100.0, 7885 + 1024)['llm_14b_int4_tok_s'] is not None            # 7.7 GB = 7,884.8 MB


def test_the_machine_sum_counts_each_memory_domain_once():
    """CPU, integrated GPU and NPU share the same RAM and the same bus: adding all three counts the memory three times. The sum goes by
    memory domain: each dedicated card separately, and from the RAM domain only the best chip"""
    rows = [{'device': 'cpu.0', 'score': 650}, {'device': 'gpu.1', 'score': 790}, {'device': 'npu.0', 'score': 710},
              {'device': 'gpu.0', 'score': 2400}]
    domains = {'cpu.0': 'ram', 'gpu.1': 'ram', 'npu.0': 'ram', 'gpu.0': 'gpu.0'}
    assert ai.machine_score(rows, domains)['total_score'] == 2400 + 790
    inv = {'devices': [{'id': 'cpu.0', 'type': 'cpu'}, {'id': 'gpu.0', 'type': 'gpu', 'shared_memory': False, 'memory_mb': 8188},
                       {'id': 'gpu.1', 'type': 'gpu', 'shared_memory': True}, {'id': 'npu.0', 'type': 'npu'}]}
    assert ai.memory_domains(inv) == domains


def test_the_memory_domain_uses_the_same_criterion_as_the_chip_memory():
    """an integrated GPU that does not report its own memory uses the RAM on the memory axis; it must fall in the RAM domain too, or the
    RAM enters the machine sum twice"""
    inv = {'devices': [{'id': 'cpu.0', 'type': 'cpu'}, {'id': 'gpu.0', 'type': 'gpu', 'shared_memory': None, 'memory_mb': None},
                       {'id': 'gpu.1', 'type': 'gpu', 'shared_memory': None, 'memory_mb': 8192}]}
    assert ai.memory_domains(inv) == {'cpu.0': 'ram', 'gpu.0': 'ram', 'gpu.1': 'gpu.1'}


def test_the_chip_fp16_is_the_fp32_accumulation_one():
    """frameworks accumulate in fp32 by default: the chip's fp16 (and the score) is that mode, comparable across cards and tools; the
    mode that accumulates in fp16 (faster on consumer cards) appears in the tests, outside the chip's number"""
    torch = pytest.importorskip('torch')
    mod = _cuda_module('_measure_cuda_policy')
    assert [count for _, _, count in mod.FP16_MODES] == [True, False]
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._test('m (fp16 accumulate)', 'fp16', out, best, notes, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (True, 0.0, 'ok'),
               0.01, counts_for_chip=False)
    assert best['fp16'] is None and out['tests'][0]['checked'] is True


# ---------------- the device index reaches every step intact ----------------
def _measure_script(monkeypatch, name, fakes):
    """load a measurement script with fake runtimes (no card and no runtime installed)"""
    import importlib.util, os, sys, types
    for mod_name, attrs in fakes.items():
        monkeypatch.setitem(sys.modules, mod_name, types.SimpleNamespace(**attrs) if isinstance(attrs, dict) else attrs)
    filepath = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', name)
    spec = importlib.util.spec_from_file_location(name[:-3] + '_index', filepath); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_clock(monkeypatch, mod):
    """the script's clock moves only when the returned advance(seconds) is called: Windows' time.sleep(0.1) can end before 0.1 s of
    perf_counter (99.885 ms on a CI runner), and a test of 'a run of 100 ms' then failed by chance"""
    import time
    now = [time.perf_counter()]
    monkeypatch.setattr(mod, 'time', types.SimpleNamespace(perf_counter=lambda: now[0]))
    return lambda seconds: now.__setitem__(0, now[0] + seconds)


def test_the_measurement_scripts_pass_the_same_device_to_every_step(monkeypatch):
    """a reassignment in main once swapped the card index for a list, and the whole CUDA measurement was lost at the end: each step
    receives the device that came in"""
    import types
    ns = types.SimpleNamespace
    torch = {'device': lambda s: s, 'Generator': lambda: ns(manual_seed=lambda s: None), 'uint8': None,
             'empty': lambda *a, **k: ns(pin_memory=lambda: 'h'), 'empty_like': lambda *a, **k: 'x',
             'cuda': ns(init=lambda: None, synchronize=lambda: None, empty_cache=lambda: None,
                        get_device_capability=lambda i: calls.append(('capability', i)) or (5, 0)), 'nn': ns(functional=ns())}
    calls = []
    cuda = _measure_script(monkeypatch, '_measure_cuda.py', {'torch': torch, 'torch.nn': torch['nn'], 'torch.nn.functional': ns()})
    monkeypatch.setattr(cuda, '_used_mb', lambda i: calls.append(('used', i)) or 0)
    monkeypatch.setattr(cuda, '_compute', lambda d, g, s, out: calls.append(('computation', d)))
    monkeypatch.setattr(cuda, '_bandwidth', lambda d, g, s, t, out, i: calls.append(('bandwidth', d, i)))
    monkeypatch.setattr(cuda, '_throughput', lambda f, s: 1.0)
    cuda.main(1, 0.01)
    assert calls == [('capability', 1), ('used', 1), ('computation', 'cuda:1'), ('bandwidth', 'cuda:1', 1), ('used', 1)]
    ov = _measure_script(monkeypatch, '_measure_openvino.py', {'numpy': {'random': ns(default_rng=lambda seed: 'rng')},
                                                              'openvino': {'Core': lambda: 'core', 'opset13': ns()}, 'openvino.opset13': {}})
    calls.clear()
    for step in ('_compute', '_int4', '_bandwidth'):
        monkeypatch.setattr(ov, step, lambda core, dev, *a, _e=step: calls.append((_e, dev)))
    ov.main('GPU.1', 0.01)
    assert calls == [('_compute', 'GPU.1'), ('_int4', 'GPU.1'), ('_bandwidth', 'GPU.1')]


def test_a_chip_whose_runtime_cannot_measure_gets_that_runtime_hint():
    """a card listed with a backend (cuda:0, from the driver tool) but no Python able to measure it must say what that runtime
    needs (the measuring module), not a generic 'install an AI runtime'"""
    inv = _inventory(); inv['devices'][3]['backends'] = [{'name': 'fake', 'index': 0}]
    r = ai.measure(inv, None, ['npu.0'], meters={'fake': lambda ctx, target, seconds: None}, declared_from=lambda inv: [],
                   measure_hints={'fake': 'install fakeml, then: hw-ai-probe set backend-python fake <that python>'})
    assert r['devices'][0]['hint'] == 'install fakeml, then: hw-ai-probe set backend-python fake <that python>'


def test_a_runtime_hint_may_depend_on_the_device():
    """a plugin may give a hint per device (a function of it) instead of one text for every chip"""
    inv = _inventory(); inv['devices'][3]['backends'] = [{'name': 'fake', 'index': 0}]
    r = ai.measure(inv, None, ['npu.0'], meters={'fake': lambda ctx, target, seconds: None}, declared_from=lambda inv: [],
                   measure_hints={'fake': lambda d: f"install fakeml for {d['id']}"})
    assert r['devices'][0]['hint'] == 'install fakeml for npu.0'


def test_the_cuda_hint_of_a_card_too_old_for_pytorch_does_not_suggest_pytorch():
    """current PyTorch builds start at compute capability 5.0: the hint for a GT 740M (sm_35) suggested the cu126 build, which does
    not run on it. Below 5.0 the hint says so, and points to DirectML when the card has it"""
    from hw_ai_probe.inventory.backends import cuda
    kepler = {'id': 'gpu.0', 'type': 'gpu', 'instructions': ['sm_35'], 'backends': [{'name': 'cuda'}, {'name': 'directml'}]}
    h = cuda.measure_hint(kepler)
    assert 'cu126' not in h and 'sm_35' in h and '5.0' in h and '--backend directml' in h
    alone = cuda.measure_hint({**kepler, 'backends': [{'name': 'cuda'}]})
    assert 'cu126' not in alone and 'directml' not in alone
    for current in ('sm_50', 'sm_86', 'sm_120'):                       # the limit itself and a two-digit major are current cards
        assert cuda.measure_hint({'id': 'gpu.0', 'type': 'gpu', 'instructions': [current], 'backends': [{'name': 'cuda'}]}) == cuda.MEASURE_HINT, current
    assert 'cu126' not in cuda.measure_hint({'id': 'gpu.0', 'type': 'gpu', 'instructions': ['sm_37'], 'backends': []})
    assert cuda.measure_hint({'id': 'gpu.0', 'type': 'gpu', 'instructions': [], 'backends': []}) == cuda.MEASURE_HINT
    assert ai.plugin_measure_hints()['cuda'] is cuda.measure_hint


def test_a_chip_without_any_runtime_is_told_only_the_runtimes_that_can_measure_it():
    """an integrated Intel GPU with only Vulkan (which does not measure) was told to install 'cuda or directml or openvino': every
    runtime that measures GPUs, CUDA included, which cannot run on it. The hint names only the runtimes whose plugin can measure the
    chip; an x86 CPU of any vendor keeps OpenVINO"""
    def hint_for(vendor, kind):
        inv = {'devices': [{'id': f'{kind}.0', 'type': kind, 'name': 'x', 'vendor': vendor, 'backends': [{'name': 'vulkan', 'index': 0}],
                            'hint': None, 'memory_mb': None, 'shared_memory': True}]}
        r = ai.measure(inv, None, [f'{kind}.0'], meters={}, declared_from=lambda inv: [], measure_hints={})
        return r['devices'][0]['hint']
    intel_gpu, nvidia_gpu, amd_cpu = hint_for('Intel Corporation', 'gpu'), hint_for('NVIDIA', 'gpu'), hint_for('AuthenticAMD', 'cpu')
    assert 'cuda' not in intel_gpu and 'openvino' in intel_gpu
    assert 'openvino' not in nvidia_gpu and 'cuda' in nvidia_gpu
    assert 'openvino' in amd_cpu


def _bandwidth_only(gb_s=71.7):
    """what a runtime that measures the bandwidth only answers (Vulkan, ADR-0024)"""
    return {'measured': ['bandwidth'], 'checked': {'bandwidth': True}, 'memory_bandwidth_gb_s': gb_s, 'check': 'ok', 'precision': None,
            'tests': [{'test': 'matrix x vector 256 MB', 'precision': 'fp16', 'runs_as': 'fp32', 'bandwidth_gb_s': gb_s, 'checked': True}]}


def test_a_runtime_that_measures_the_bandwidth_only_is_not_failed_for_the_compute_it_never_tried():
    """an integrated GPU measured only through Vulkan: the bandwidth it measured checked, so the row is checked; int8 and fp16 stay
    null (no score: nothing is made up) and the LLM ceilings come from that bandwidth"""
    inv = _inventory(); inv['devices'][2]['backends'] = [{'name': 'vulkan', 'index': 0}]
    r = ai.measure(inv, None, ['gpu.1'], meters={'vulkan': lambda ctx, target, seconds: _bandwidth_only()}, declared_from=lambda inv: [])
    row = r['devices'][0]
    assert row['backend'] == 'vulkan' and row['checked'] is True and row['memory_bandwidth_gb_s'] == 71.7
    assert row['int8_tops'] is None and row['fp16_tops'] is None and row['score'] is None
    assert 'not measured by vulkan' in row['check']
    assert any(v for k, v in row.items() if k.startswith('llm_'))


def test_a_runtime_that_did_not_try_the_compute_does_not_hide_one_that_measured_it():
    """the Arc measured by OpenVINO (a score) and by Vulkan (bandwidth only): the OpenVINO row stays, even when an OpenVINO test
    missed its check, because the Vulkan row has no compute to offer; its tests are still listed"""
    inv = _inventory(); inv['devices'][2]['backends'] = [{'name': 'openvino', 'device': 'GPU.0'}, {'name': 'vulkan', 'index': 0}]
    partial = {'checked': {'fp16': True, 'int8': False, 'bandwidth': True}, 'fp16_tops': 3.1, 'memory_bandwidth_gb_s': 48.6, 'precision': 'f16',
               'tests': [{'test': 'matmul 4096', 'precision': 'int8', 'runs_as': 'int8', 'error_pct': 90.0, 'checked': False}]}
    r = ai.measure(inv, None, ['gpu.1'], meters={'openvino': lambda c, t, s: partial, 'vulkan': lambda c, t, s: _bandwidth_only()},
                   declared_from=lambda inv: [])
    assert r['devices'][0]['backend'] == 'openvino' and r['devices'][0]['score'] is not None
    assert {t['backend'] for t in r['tests']} == {'openvino', 'vulkan'}


def test_a_runtime_that_measured_compute_wins_over_vulkan_even_without_a_score():
    """a weak integrated GPU: DirectML checked its fp16 but every bandwidth size ran out of memory (no score, not fully checked),
    and Vulkan checked the bandwidth. The row must keep the measured compute, not the runtime that never tried it"""
    inv = _inventory(); inv['devices'][2]['backends'] = [{'name': 'directml', 'index': 0}, {'name': 'vulkan', 'index': 0}]
    no_bandwidth = {'checked': {'fp16': True, 'bandwidth': False}, 'fp16_tops': 3.1, 'precision': 'f16',
                    'tests': [{'test': 'matmul 4096', 'precision': 'int8', 'runs_as': None, 'error_pct': None, 'checked': False}]}
    r = ai.measure(inv, None, ['gpu.1'], meters={'directml': lambda c, t, s: no_bandwidth, 'vulkan': lambda c, t, s: _bandwidth_only()},
                   declared_from=lambda inv: [])
    assert r['devices'][0]['backend'] == 'directml' and r['devices'][0]['fp16_tops'] == 3.1


def test_a_gpu_that_lists_vulkan_without_wgpu_is_told_to_install_it():
    """a GPU with only Vulkan, and no Python with wgpu: the row says what Vulkan needs in order to measure"""
    inv = _inventory(); inv['devices'][2]['backends'] = [{'name': 'vulkan', 'index': 0}]
    r = ai.measure(inv, None, ['gpu.1'], meters={'vulkan': lambda c, t, s: None}, declared_from=lambda inv: [])
    assert 'pip install wgpu numpy' in r['devices'][0]['hint'] and 'set backend-python vulkan' in r['devices'][0]['hint']


def test_every_measuring_plugin_says_its_module_and_what_to_install():
    """each plugin that measures declares the module its Python needs (MODULE, used by set backend-python and the search) and the
    hint for when no Python has it (MEASURE_HINT, naming that backend in set backend-python)"""
    from hw_ai_probe.inventory import backends
    for name, mod in backends.discover():
        if hasattr(mod, 'measure'):
            assert getattr(mod, 'MODULE', None), name
            assert f'set backend-python {name}' in getattr(mod, 'MEASURE_HINT', ''), name


def test_an_old_nvidia_card_without_fp16_units_counts_its_fp32_rate():
    """a Maxwell card (GeForce 930M: compute capability 5.0, 3 SMs at 941 MHz, 64-bit bus) has no fp16 or int8 units: fp16 runs at
    the fp32 rate (128 FMA per SM per cycle), as a CPU without native fp16 does; int8 stays null. Small numbers keep two decimals
    (one decimal would turn a small chip into 0.0)"""
    from hw_ai_probe.inventory.backends import cuda
    r = cuda.capability(None, attributes=lambda: {0: {16: 3, 13: 941000, 36: 900000, 37: 64, 75: 5, 76: 0}})[0]
    assert r['declared_fp16_tops'] == 0.72 and r['declared_int8_tops'] is None
    assert r['declared_memory_bandwidth_gb_s'] == pytest.approx(14.4)


def test_the_benchmark_can_be_limited_to_one_runtime():
    """a chip with two runtimes (cuda and directml) can be measured by one of them only (--backend): a runtime that is unsafe on
    that chip is never started"""
    inv = _inventory(); inv['devices'][1]['backends'] = [{'name': 'cuda', 'index': 0}, {'name': 'directml', 'index': 1}]
    called = []
    meter = lambda name: (lambda ctx, target, seconds: called.append(name))
    ai.measure(inv, None, [inv['devices'][1]['id']], meters={'cuda': meter('cuda'), 'directml': meter('directml')},
               declared_from=lambda inv: [], backends=['cuda'])
    assert called == ['cuda']


def test_a_chip_without_any_of_the_chosen_runtimes_is_left_out():
    """with --backend cuda, a chip that only has openvino was not measured because it was excluded, not because its runtime is
    missing: it must not come out as 'no AI runtime' with a hint to install what may already be there"""
    inv = _inventory(); inv['devices'][1]['backends'] = [{'name': 'cuda', 'index': 0}]
    inv['devices'][0]['backends'] = [{'name': 'openvino', 'device': 'CPU'}]
    r = ai.measure(inv, None, [inv['devices'][0]['id'], inv['devices'][1]['id']], meters={'cuda': lambda c, t, s: None,
                   'openvino': lambda c, t, s: None}, declared_from=lambda inv: [], measure_hints={}, backends=['cuda'])
    assert [x['device'] for x in r['devices']] == [inv['devices'][1]['id']]


def test_a_maxwell_card_has_its_declared_fp16_and_no_int8():
    """the GeForce 930M (compute capability 5.0, 3 SMs) came out with no declared TOPS: Maxwell has no fast fp16 nor int8 dot
    product, so its fp16 runs as fp32 (the core rate) and the int8 stays unknown"""
    from hw_ai_probe.inventory.backends import cuda
    m930 = cuda.capability(None, attributes=lambda: {0: {16: 3, 13: 941000, 36: 900000, 37: 64, 75: 5, 76: 0}})[0]
    assert m930['declared_fp16_tops'] == pytest.approx(3 * 0.941e9 * 256 / 1e12, abs=0.05)
    assert m930['declared_int8_tops'] is None and m930['declared_memory_bandwidth_gb_s'] == 14.4
    tegra = cuda.capability(None, attributes=lambda: {0: {16: 2, 13: 1000000, 36: 1600000, 37: 64, 75: 5, 76: 3}})[0]
    assert tegra['declared_fp16_tops'] == pytest.approx(2 * 1e9 * 512 / 1e12, abs=0.05)          # 5.3 does native fp16 at twice fp32


def test_a_chip_without_native_int8_still_checks_and_says_why():
    """the HD 520 (int8 emulated) and the 930M (int8 not available) came out checked=false with no problem, as if a measure had failed,
    though every number that came out passed: a precision the chip does not run natively is left out, said in check, and does not fail
    the row nor the machine; an int8 that ran and missed the tolerance still fails (ADR-0017)"""
    no_int8 = {'checked': {'int8': False, 'fp16': True, 'bandwidth': True}, 'check': 'fp16 ok'}
    def int8_test(**k): return {'test': 'matmul 4096', 'precision': 'int8', 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None, 'checked': False, **k}
    emulated = {**_m(None, 0.42, 9.0, [int8_test(runs_as='fp32', error_pct=1.7)]), **no_int8}
    unavailable = {**_m(None, 0.5, 12.8, [int8_test(runs_as='int8', error_pct=None)]), **no_int8}
    missed = {**_m(None, 0.5, 12.8, [int8_test(runs_as='int8', error_pct=40.0)]), **no_int8}
    for meter, ok in ((emulated, True), (unavailable, True), (missed, False)):
        r = ai.measure(_inventory(), None, ['cpu.0'], meters={'openvino': lambda c, a, s, m=meter: m}, declared_from=lambda inv: [])
        row = r['devices'][0]
        assert row['checked'] is ok and r['checked'] is ok and row['int8_tops'] is None and row['fp16_tops'] is not None, meter
        assert ('int8: not run natively by this chip with openvino' in row['check']) is ok
    nothing = {**_m(None, None, None, [int8_test(runs_as='int8', error_pct=None)]), 'checked': {'int8': False, 'fp16': False, 'bandwidth': False}}
    r = ai.measure(_inventory(), None, ['cpu.0'], meters={'openvino': lambda c, a, s: nothing}, declared_from=lambda inv: [])
    assert r['devices'][0]['checked'] is False                       # with nothing measured there is nothing that checked


def test_the_hint_without_a_runtime_names_only_the_runtimes_asked_for():
    """--backend cuda on a GPU that cuda could not measure answered 'install PyTorch ...; or install DirectML ... set backend-python
    directml', though DirectML was configured and left out by the option: the hint names only the runtimes the run could use"""
    hints = {'cuda': 'install PyTorch with CUDA', 'directml': 'install DirectML'}
    r = ai.measure(_inventory(), None, ['gpu.0'], meters={'cuda': lambda c, a, s: None, 'directml': lambda c, a, s: None},
                   declared_from=lambda inv: [], measure_hints=hints, backends=['cuda'])
    g = r['devices'][0]
    assert g['problem'] and g['hint'] == 'install PyTorch with CUDA'
    r = ai.measure(_inventory(), None, ['gpu.0'], meters={'cuda': lambda c, a, s: None, 'directml': lambda c, a, s: None},
                   declared_from=lambda inv: [], measure_hints=hints)
    assert 'PyTorch' in r['devices'][0]['hint'] and 'DirectML' in r['devices'][0]['hint']      # without --backend, every runtime of the chip


def test_each_chip_has_its_peak_temperature_and_the_cpu_one_while_it_was_measured():
    """the temperatures were only watched by hand, outside the tool: each chip row keeps the hottest reading of its own sensor and
    of the CPU while that chip was measured (an integrated GPU without its own sensor shares the CPU die: the CPU peak tells); a
    chip with no sensor has null; a sensor that fails does not stop the measure"""
    calls = []
    def temperatures():
        calls.append(1); n = len(calls)
        return [{'device': 'cpu.0', 'temperature_c': 50.0 + 10 * n}, {'device': 'gpu.0', 'temperature_c': 40.0 + 5 * n}]
    meters = {'openvino': lambda c, a, s: _m(1.0, 1.0, 50.0, []), 'cuda': lambda c, a, s: _m(2.0, 2.0, 100.0, [])}
    r = ai.measure(_inventory(), None, ['gpu.0', 'gpu.1'], meters=meters, declared_from=lambda inv: [], temperatures_fn=temperatures)
    g0, g1 = r['devices']
    assert len(calls) >= 4                                            # at least before and after each chip
    assert g0['peak_temperature_c'] is not None and g0['peak_cpu_temperature_c'] > g0['peak_temperature_c']
    assert g1['peak_temperature_c'] is None and g1['peak_cpu_temperature_c'] > g0['peak_cpu_temperature_c']   # measured after gpu.0
    broken = ai.measure(_inventory(), None, ['gpu.1'], meters=meters, declared_from=lambda inv: [],
                        temperatures_fn=lambda: (_ for _ in ()).throw(OSError('sensor gone')))['devices'][0]
    assert broken['fp16_tops'] == 1.0 and broken['peak_temperature_c'] is None and broken['peak_cpu_temperature_c'] is None
    assert contract.validate(r, 'run benchmark ai') == []


def test_the_sampler_reads_while_the_chip_is_measured_and_survives_bad_or_slow_sensors():
    """the test above used instant meters, so the periodic reading never ran: one that only read before and after would pass. Here the
    measure lasts several periods; a reading that is not a number is skipped; a sensor stuck past the wait does not hold the measure"""
    import threading, time as _time
    calls = []
    def read(): calls.append(1); return [{'device': 'cpu.0', 'temperature_c': 50.0 + len(calls)}, {'device': 'gpu.0', 'temperature_c': 'n/a'}]
    with ai._peaks(read, every_s=0.02) as peaks: _time.sleep(0.2)
    assert len(calls) >= 3 and peaks == {'cpu.0': 50.0 + len(calls)}   # before, after and at least one in between (a busy machine reads few)
    release = threading.Event()
    def stuck(): release.wait(5); return []
    t = _time.perf_counter()
    with ai._peaks(stuck, every_s=0.01, wait_s=0.1, final=False) as peaks: _time.sleep(0.05)
    release.set()
    assert _time.perf_counter() - t < 1.0 and peaks == {}


def test_the_benchmark_reads_the_sensors_with_its_inventory_and_only_for_chips_it_measures(monkeypatch):
    """the tests replace the real sensors (conftest); here the default reading must get the inventory already collected (without it,
    each reading would collect it again) and a chip with no runtime to measure it gets no reading"""
    seen = []
    monkeypatch.setattr(ai, '_temperatures', lambda inventory=None: seen.append(inventory) or [{'device': 'gpu.1', 'temperature_c': 60.0}])
    inv = _inventory()
    r = ai.measure(inv, None, ['gpu.1', 'npu.0'], meters={'openvino': lambda c, a, s: _m(1.0, 1.0, 50.0, []) if a == 'GPU.0' else None},
                   declared_from=lambda inv: [])
    assert seen and all(x is inv for x in seen)
    rows = {x['device']: x for x in r['devices']}
    assert rows['gpu.1']['peak_temperature_c'] == 60.0
    before = len(seen)
    ai.measure(inv, None, ['npu.0'], meters={}, declared_from=lambda inv: [])
    assert len(seen) == before                                        # no runtime: nothing measured, no sensor read


def test_cuda_a_run_slower_than_the_test_is_the_measure_and_past_the_limit_nothing_starts(monkeypatch):
    """the same as in OpenVINO (ADR-0020), without a card: a run longer than the whole test is the measure (no windows, no latency
    runs); past the time limit the plugin gives, a test does not start and says so"""
    import types, time
    ns = types.SimpleNamespace
    torch = {'cuda': ns(synchronize=lambda: None, empty_cache=lambda: None), 'nn': ns(functional=ns())}
    mod = _measure_script(monkeypatch, '_measure_cuda.py', {'torch': torch, 'torch.nn': torch['nn'], 'torch.nn.functional': ns()})
    runs, advance = [], _fake_clock(monkeypatch, mod)
    def slow(a, b): runs.append(1); advance(0.1); return 0
    out, best, notes = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._test('slow', 'fp16', out, best, notes, lambda: (1, 2), slow, 10 ** 9, lambda c, a, b: (True, 0.0, 'ok'), 0.01)
    t = out['tests'][0]
    assert t['checked'] and len(runs) == 1 and t['latency_ms'] == pytest.approx(100, abs=0.01)
    assert any('one run took' in n and 'timed by that run' in n for n in notes)
    monkeypatch.setattr(mod, 'DEADLINE', mod.time.perf_counter() - 1); monkeypatch.setattr(mod, 'BUDGET_S', 450)
    mod._test('late', 'fp16', out, best, notes, lambda: pytest.fail('nothing may start past the limit'), slow, 1, lambda c, a, b: (True, 0.0, 'ok'), 0.01)
    assert len(out['tests']) == 1 and notes[-1] == 'fp16 late: left out (the measure reached its 450 s limit)'


def test_each_measuring_plugin_gives_its_script_a_limit_below_its_own_timeout(monkeypatch):
    """the plugin kills the script at MEASURE_TIME_S; the script gets a shorter limit, so it stops starting tests in time to answer"""
    import types
    from hw_ai_probe.inventory.backends import cuda, openvino
    calls = []
    ctx = types.SimpleNamespace(import_module=lambda name: object(), python_for=lambda *a, **k: 'py', cache_mb=lambda: 4.0,
                                memory=lambda: {'memory_available_mb': 8000}, run_cmd=lambda cmd, timeout: calls.append((cmd, timeout)) or '{}')
    openvino.measure(ctx, 'GPU.1', 2.0); cuda.measure(ctx, 0, 2.0)
    assert len(calls) == 2
    for cmd, timeout in calls: assert 0 < float(cmd[-1]) < timeout, (cmd, timeout)


def test_a_chip_the_runtimes_asked_for_do_not_measure_is_an_error_before_measuring(monkeypatch, capsys):
    """'run benchmark ai cpu.0 --backend cuda' answered 0 with no chip and no reason: the chip vanished from the result. A chip asked
    for by name that none of the runtimes in --backend measures, or a --backend that measures no chip of the machine, is an error
    before measuring, and the hint names the runtimes that measure it"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'plugin_meters', lambda: {'cuda': lambda c, a, s: None, 'openvino': lambda c, a, s: None})
    monkeypatch.setattr(ai, 'measure', lambda *a, **k: pytest.fail('nothing may be measured'))
    capsys.readouterr()
    assert main.console(collect=_inventory).run(['run', 'benchmark', 'ai', 'cpu.0', '--backend', 'cuda', '-o', 'json']) == 2
    e = json.loads(capsys.readouterr().out)          # -o json: the error is JSON on stdout
    assert e == {'error': 'cpu.0 is not measured by cuda', 'hint': 'measure it with: --backend openvino'}
    only_cpu = _inventory(); only_cpu['devices'] = only_cpu['devices'][:1]
    assert main.console(collect=lambda: only_cpu).run(['run', 'benchmark', 'ai', '--backend', 'cuda', '-o', 'json']) == 2
    e = json.loads(capsys.readouterr().out)          # -o json: the error is JSON on stdout
    assert e == {'error': 'no device of this machine is measured by cuda', 'hint': 'the runtimes that measure them: openvino'}


def test_an_unwritable_file_is_an_error_before_measuring(monkeypatch, capsys, tmp_path):
    """with --file where nothing can be written, the CPU was measured for 101 s before the error, and the measure was lost: the path is
    tried first, and the result file is not created before there is a result"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'measure', lambda *a, **k: pytest.fail('nothing may be measured'))
    blocker = tmp_path / 'a_file'; blocker.write_text('x')
    capsys.readouterr()
    assert main.console(collect=_inventory).run(['run', 'benchmark', 'ai', 'cpu.0', '--file', str(blocker / 'ai.json'), '-o', 'json']) == 2
    e = json.loads(capsys.readouterr().out)          # -o json: the error is JSON on stdout
    assert e['error'].startswith('could not write ') and 'ai.json' in e['error'] and '--file' in e['hint']
    monkeypatch.setattr(ai, 'measure', lambda *a, **k: 1 / 0)
    target = tmp_path / 'new' / 'ai.json'
    assert main.console(collect=_inventory).run(['run', 'benchmark', 'ai', 'cpu.0', '--file', str(target)]) != 0   # the measure failed
    assert target.parent.is_dir() and list(target.parent.iterdir()) == []      # tried, nothing left behind


def test_a_gpu_with_only_a_bandwidth_runtime_also_hints_compute_runtimes():
    """a GPU listing only vulkan (without wgpu) used to hint only wgpu, hiding that OpenVINO or DirectML can measure TOPS and score;
    with --backend vulkan the hint stays focused on vulkan only"""
    inv = _inventory(); inv['devices'][2]['vendor'] = 'Intel Corporation'
    inv['devices'][2]['backends'] = [{'name': 'vulkan', 'index': 0}]
    r = ai.measure(inv, None, ['gpu.1'], meters={'vulkan': lambda c, t, s: None}, declared_from=lambda inv: [])
    h = r['devices'][0]['hint']
    assert 'pip install wgpu numpy' in h and 'set backend-python vulkan' in h
    assert 'openvino' in h and 'directml' in h and 'TOPS' in h and 'score' in h and 'cuda' not in h
    r_only = ai.measure(inv, None, ['gpu.1'], meters={'vulkan': lambda c, t, s: None}, declared_from=lambda inv: [], backends=['vulkan'])
    h_only = r_only['devices'][0]['hint']
    assert 'pip install wgpu numpy' in h_only and 'openvino' not in h_only and 'directml' not in h_only


def test_a_chip_measured_only_by_a_bandwidth_runtime_is_told_what_gives_it_tops_and_a_score():
    """the Arc with only wgpu came out measured by Vulkan (bandwidth, no score) and with no hint: nothing said that OpenVINO or
    DirectML would give it TOPS and a score. The row is measured (no problem), and its hint says what to add; with --backend vulkan
    the user asked for the bandwidth only, and a chip whose compute runtime was measured needs no hint"""
    inv = _inventory(); inv['devices'][2]['vendor'] = 'Intel Corporation'
    inv['devices'][2]['backends'] = [{'name': 'vulkan', 'index': 0}]
    vulkan = {'vulkan': lambda c, t, s: _bandwidth_only()}
    row = ai.measure(inv, None, ['gpu.1'], meters=vulkan, declared_from=lambda inv: [])['devices'][0]
    assert row['backend'] == 'vulkan' and row['problem'] is None
    assert 'TOPS' in row['hint'] and 'score' in row['hint'] and 'openvino' in row['hint'] and 'directml' in row['hint']
    assert 'cuda' not in row['hint'] and 'wgpu' not in row['hint']
    only = ai.measure(inv, None, ['gpu.1'], meters=vulkan, declared_from=lambda inv: [], backends=['vulkan'])['devices'][0]
    assert only['hint'] is None
    inv['devices'][2]['backends'] = [{'name': 'openvino', 'device': 'GPU.0'}, {'name': 'vulkan', 'index': 0}]
    lacks = ai.measure(inv, None, ['gpu.1'], meters={**vulkan, 'openvino': lambda c, t, s: None}, declared_from=lambda inv: [])['devices'][0]
    assert lacks['backend'] == 'vulkan' and 'OpenVINO' in lacks['hint'] and 'set backend-python openvino' in lacks['hint']
    failed = {'vulkan': lambda c, t, s: {'problem': 'device not seen', 'hint': 'update the GPU driver and wgpu'}}
    broken = ai.measure(inv, None, ['gpu.1'], meters=failed, declared_from=lambda inv: [])['devices'][0]
    assert broken['problem'] == 'device not seen' and broken['hint'] == 'update the GPU driver and wgpu'   # its own hint stays


def test_the_benchmark_hint_still_names_wgpu_when_the_inventory_already_hints_tops_and_score():
    """the inventory now gives a GPU with only Vulkan the hint for TOPS and score; with nothing installed the benchmark row must
    still say to install wgpu for the bandwidth, not only repeat the inventory hint"""
    from hw_ai_probe.inventory import backends, common
    inv = _inventory(); inv['devices'][2]['vendor'] = 'Intel Corporation'; inv['devices'][2]['backends'] = [{'name': 'vulkan', 'index': 0}]
    common.give_hints(inv['devices'], backends.discover())
    assert 'TOPS' in inv['devices'][2]['hint']
    h = ai.measure(inv, None, ['gpu.1'], meters={'vulkan': lambda c, t, s: None}, declared_from=lambda inv: [])['devices'][0]['hint']
    assert 'pip install wgpu numpy' in h and 'TOPS' in h and 'openvino' in h
