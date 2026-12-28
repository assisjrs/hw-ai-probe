"""The Vulkan measurement (wgpu over Vulkan): the plugin that starts it and the script that runs in the Python that has wgpu. It
measures the memory bandwidth only (ADR-0024). FAKE runtimes here (no card, no wgpu); the real measurement runs outside the suite."""
import json
import sys
import types

from test_ai import _measure_script

ns = types.SimpleNamespace

SUMMARY = """Devices:
========
GPU0:
\tvendorID           = 0x8086
\tdeviceID           = 0x7d55
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Integrated GPU
GPU1:
\tvendorID           = 0x10de
\tdeviceID           = 0x28a0
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = Discrete GPU
GPU2:
\tvendorID           = 0x10de
\tdeviceID           = 0x28a0
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = Discrete GPU
"""


# ---------------- the plugin ----------------
def _ctx(calls, output='{"checked": {}}', python='py', available_mb=3000):
    def run_cmd(cmd, t):
        if cmd[0] == 'vulkaninfo': return SUMMARY
        calls.append(cmd); return output
    return ns(system='Linux', python_for=lambda backend, module, accepts=None: calls.append(('python_for', backend, module, accepts)) and None or python,
              find=lambda name: name, cache_mb=lambda: 4.0, memory=lambda: {'memory_mb': 8096, 'memory_available_mb': available_mb},
              run_cmd=run_cmd)


def test_vulkan_measures_the_device_in_the_python_that_has_wgpu():
    """the measurement runs isolated (-I) in the Python that has wgpu, with the Vulkan index of the inventory, the bandwidth sizes
    above the GPU cache that fit in the free RAM, the time limit (ADR-0020), and the PCI model of that device"""
    from hw_ai_probe import ai
    from hw_ai_probe.inventory.backends import vulkan
    calls = []
    r = vulkan.measure(_ctx(calls), 1, 2.0)
    assert calls[0][:3] == ('python_for', 'vulkan', 'wgpu')
    cmd = calls[1]
    assert cmd[1] == '-I' and cmd[2].endswith('_measure_vulkan.py')
    assert cmd[3:] == ['1', '2.0', '256', str(ai.measure_limit_s(vulkan.MEASURE_TIME_S)), 'pci:10de:28a0', '0', '2']
    assert r == {'checked': {}, 'measured': ['bandwidth']}


def test_the_vulkan_answer_says_it_measures_the_bandwidth_only():
    """the plugin adds what Vulkan measures (its MEASURES, the one place that says it), so a chip is not failed for the compute
    it never tried (ADR-0024); a problem stays a problem"""
    from hw_ai_probe.inventory.backends import vulkan
    assert vulkan.MEASURES == ('bandwidth',)
    assert vulkan.measure(_ctx([], output='{"checked": {"bandwidth": true}}'), 0, 2.0)['measured'] == ['bandwidth']
    problem = vulkan.measure(_ctx([], output='{"problem": "x", "hint": "y"}'), 0, 2.0)
    assert problem == {'problem': 'x', 'hint': 'y'}


def test_vulkan_takes_only_a_python_that_also_has_numpy():
    """wgpu does not bring NumPy, which the script needs for the data and the check: an environment with wgpu alone must not be
    taken when a later one has both"""
    from hw_ai_probe.inventory.backends import vulkan
    calls = []
    vulkan.measure(_ctx(calls), 1, 2.0)
    accepts = calls[0][3]
    assert 'numpy' in accepts[0] and 'wgpu' in accepts[0] and accepts[1](True) and not accepts[1](False) and not accepts[1](None)


def test_vulkan_tells_two_cards_of_the_same_model_apart_by_their_order():
    """the measuring process numbers its Vulkan devices on its own (wgpu may skip or reorder some): the device goes to the script by
    its PCI model, and the second card of a model is the second of the two of that model"""
    from hw_ai_probe.inventory.backends import vulkan
    calls = []
    vulkan.measure(_ctx(calls), 2, 2.0)
    assert calls[1][-3:] == ['pci:10de:28a0', '1', '2']
    vulkan.measure(_ctx(calls), 0, 2.0)
    assert calls[-1][-3:] == ['pci:8086:7d55', '0', '1']


def test_vulkan_without_its_python_or_without_a_device_index_does_not_measure():
    from hw_ai_probe.inventory.backends import vulkan
    calls = []
    assert vulkan.measure(_ctx(calls, python=None), 0, 2.0) is None
    assert vulkan.measure(_ctx(calls), None, 2.0) is None
    assert [c for c in calls if c[0] != 'python_for'] == []


def test_vulkan_does_not_start_a_measurement_that_does_not_fit_in_ram():
    """the matrix is built in the host RAM before it goes to the card: the same limit as the other runtimes (ADR-0014)"""
    from hw_ai_probe.inventory.backends import vulkan
    calls = []
    r = vulkan.measure(_ctx(calls, available_mb=300), 0, 2.0)
    assert [c for c in calls if c[0] != 'python_for'] == []
    assert 'free' in r['hint']


def test_vulkan_gives_a_problem_when_the_script_gives_no_answer():
    from hw_ai_probe.inventory.backends import vulkan
    r = vulkan.measure(_ctx([], output=''), 0, 2.0)
    assert 'Vulkan' in r['problem'] and r['hint']


def test_vulkan_measures_any_gpu_and_says_what_to_install():
    """Vulkan runs on GPUs of every vendor, so its plugin has no can_measure; without wgpu the hint names the packages"""
    from hw_ai_probe.inventory.backends import vulkan
    assert vulkan.MEASURED_TYPES == ('gpu',) and not hasattr(vulkan, 'can_measure')
    assert 'pip install wgpu numpy' in vulkan.MEASURE_HINT


# ---------------- the script ----------------
def _script(monkeypatch):
    return _measure_script(monkeypatch, '_measure_vulkan.py', {'numpy': ns(), 'wgpu': ns()})


def _adapter(backend, kind, vendor_id, device_id, name='gpu'):
    return ns(info={'backend_type': backend, 'adapter_type': kind, 'vendor_id': vendor_id, 'device_id': device_id, 'device': name})


def test_the_vulkan_script_picks_the_device_by_its_pci_model(monkeypatch):
    """wgpu lists each GPU once per API (Vulkan, D3D12, OpenGL) and may list them in another order than vulkaninfo: the script takes
    only the Vulkan ones that are not software, and the n-th of the PCI model it was given"""
    mod = _script(monkeypatch)
    listed = [_adapter('D3D12', 'DiscreteGPU', 0x10de, 0x28a0, 'dx'), _adapter('Vulkan', 'DiscreteGPU', 0x10de, 0x28a0, 'first'),
              _adapter('Vulkan', 'CPU', 0x10005, 0, 'software'), _adapter('Vulkan', 'IntegratedGPU', 0x8086, 0x7d55, 'igpu'),
              _adapter('Vulkan', 'DiscreteGPU', 0x10de, 0x28a0, 'second')]
    assert mod.pick(listed, 0, 'pci:8086:7d55', 0).info['device'] == 'igpu'
    assert mod.pick(listed, 0, 'pci:10de:28a0', 1).info['device'] == 'second'
    assert mod.pick(listed, 0, 'pci:10de:28a0', 2) is None                       # not there: no guess
    assert mod.pick(listed, 1, '-', 0) is None                                   # no model: vulkaninfo's index counts software devices, no guess


def test_the_vulkan_script_does_not_pick_between_twins_when_one_is_missing(monkeypatch):
    """wgpu skips a card it cannot use: with two identical ones, the only one left may be the first or the second"""
    mod = _script(monkeypatch)
    listed = [_adapter('Vulkan', 'DiscreteGPU', 0x10de, 0x28a0, 'one of the two')]
    assert mod.pick(listed, 0, 'pci:10de:28a0', 0, 2) is None
    assert mod.pick(listed, 0, 'pci:10de:28a0', 0, 1).info['device'] == 'one of the two'


def test_a_vulkan_result_that_does_not_match_is_neither_timed_nor_counted(monkeypatch):
    """a matrix × vector whose result differs from NumPy must not be timed nor count; a size that fails to build is a note"""
    mod = _script(monkeypatch)
    def never(*a): raise AssertionError('timed a result that did not check')
    monkeypatch.setattr(mod, '_throughput', never)
    cases = {256: lambda: (lambda: 1, 'wrong', 'ref', 2 ** 28, 0.001, 0.01), 512: lambda: (_ for _ in ()).throw(MemoryError('out of memory'))}
    monkeypatch.setattr(mod, '_case', lambda device, mb, rng: cases[mb]())
    monkeypatch.setattr(mod, '_error', lambda y, ref: 0.0 if y == ref else 1.0)
    out = {'checked': {}, 'check': []}
    mod._bandwidth('device', 0.01, [256, 512], out)
    assert out['checked'] == {'bandwidth': False} and 'memory_bandwidth_gb_s' not in out
    assert [(t['checked'], t['error_pct']) for t in out['tests']] == [(False, 100.0), (False, None)]
    assert 'relative error' in out['check'][0] and 'failed' in out['check'][0]


def test_a_vulkan_result_that_matches_is_timed_and_the_best_size_counts(monkeypatch):
    mod = _script(monkeypatch)
    rates = {256: 800.0, 512: 440.0}                                             # dispatches per second
    monkeypatch.setattr(mod, '_case', lambda device, mb, rng: (lambda: rates[mb], 'ref', 'ref', mb * 2 ** 20, 0.001, 0.01))
    monkeypatch.setattr(mod, '_throughput', lambda run, seconds: run())
    monkeypatch.setattr(mod, '_error', lambda y, ref: 0.0)
    out = {'checked': {}, 'check': []}
    mod._bandwidth('device', 0.01, [256, 512], out)
    assert out['checked'] == {'bandwidth': True} and out['memory_bandwidth_gb_s'] == round(2 ** 29 * 440 / 1e9, 1)
    assert all(t['checked'] and t['precision'] == 'fp16' and t['runs_as'] == 'fp32' for t in out['tests'])


def test_each_vulkan_run_lasts_long_enough_for_the_read_back_not_to_count(monkeypatch):
    """every run ends with one read back (a submit and a wait): with a fixed 10 dispatches, a 1 TB/s card ran 2.7 ms per run and the
    read back took up to a third of it. Each run takes as many dispatches as fill RUN_TARGET_S; a slow GPU, one"""
    mod = _script(monkeypatch)
    assert mod._dispatches_per_run(0.0005) == round(mod.RUN_TARGET_S / 0.0005)
    assert mod._dispatches_per_run(1.0) == 1 and mod._dispatches_per_run(0.0) >= 1


def test_a_vulkan_size_above_what_a_shader_can_read_is_not_built(monkeypatch):
    """a size above the device's largest storage buffer cannot run: it is refused before the matrix takes the host RAM"""
    mod = _script(monkeypatch)
    rng = ns(standard_normal=lambda *a, **k: (_ for _ in ()).throw(AssertionError('built a matrix that cannot run')))
    device = ns(limits={'max-storage-buffer-binding-size': 128 * 2 ** 20})
    try: mod._case(device, 256, rng); assert False, 'no error'
    except MemoryError as e: assert '128 MB' in str(e)


def test_the_vulkan_timing_fields_are_only_what_was_measured(monkeypatch):
    """startup_s is the time to the first CHECKED result (a failed one does not set it); release_s is not reported (wgpu frees the
    buffers later); compile_s is the time to build the first pipeline, not the device"""
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_case', lambda device, mb, rng: (lambda: 1, 'wrong', 'ref', 2 ** 28, 0.001, 0.05))
    monkeypatch.setattr(mod, '_error', lambda y, ref: 1.0)
    out = {'checked': {}, 'check': []}
    mod._bandwidth('device', 0.01, [256], out)
    assert 'startup_s' not in out and 'release_s' not in out and out['compile_s'] == 0.05
    monkeypatch.setattr(mod, '_device', lambda *a: ('device', 'GPU'))
    monkeypatch.setattr(mod, '_bandwidth', lambda device, seconds, sizes, out: None)
    r = mod.main(0, 0.01, [256], None, 'pci:10de:28a0', 0)
    assert r['release_s'] is None and r['startup_s'] is None and r['compile_s'] is None


def test_a_slow_vulkan_run_is_itself_the_measure(monkeypatch):
    """a run longer than SLOW_RUN_FACTOR times the test is the measure: it is not repeated in time windows (ADR-0020)"""
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_case', lambda device, mb, rng: (lambda: 1, 'ref', 'ref', 10 ** 9, 1.0, 0.01))
    monkeypatch.setattr(mod, '_throughput', lambda *a, **k: (_ for _ in ()).throw(AssertionError('repeated a slow run')))
    monkeypatch.setattr(mod, '_error', lambda y, ref: 0.0)
    out = {'checked': {}, 'check': []}
    mod._bandwidth('device', 0.01, [256], out)
    assert out['memory_bandwidth_gb_s'] == 1.0 and 'timed by that run' in out['check'][0]


def test_past_its_time_limit_the_vulkan_script_starts_no_test(monkeypatch):
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_case', lambda *a: (_ for _ in ()).throw(AssertionError('started a test past the time limit')))
    mod._set_limit(0)
    out = {'checked': {}, 'check': []}
    mod._bandwidth('device', 0.01, [256, 512], out)
    mod._set_limit(None)
    assert out['tests'] == [] and out['checked'] == {'bandwidth': False} and out['check'][0].count('left out') == 2


def test_the_vulkan_script_answers_no_compute(monkeypatch):
    """the script measures the bandwidth only: no float type and no int8 precision in its answer"""
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_device', lambda *a: ('device', 'GPU name'))
    monkeypatch.setattr(mod, '_bandwidth', lambda device, seconds, sizes, out: out['checked'].update(bandwidth=True))
    r = mod.main(0, 0.01, [256], None, 'pci:10de:28a0', 0)
    assert r['checked'] == {'bandwidth': True} and 'measured' not in r
    assert r['precision'] is None and r['int8_runs_as'] is None
    json.dumps(r)


def test_the_vulkan_script_says_when_the_device_is_not_found(monkeypatch):
    mod = _script(monkeypatch)
    monkeypatch.setattr(mod, '_device', lambda *a: None)
    r = mod.main(0, 0.01, [256], None, 'pci:10de:28a0', 3)
    assert 'pci:10de:28a0' in r['problem'] and r['hint']


def test_the_vulkan_script_says_which_module_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, 'wgpu', None)
    mod = _measure_script(monkeypatch, '_measure_vulkan.py', {'numpy': ns()})
    r = mod.main(0, 0.01, [256])
    assert 'wgpu' in r['problem'] and 'pip install' in r['hint']
