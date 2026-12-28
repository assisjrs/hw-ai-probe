"""Backend plugins: each one with FAKE outputs/modules; what does not exist disappears without an error."""
import types

from hw_ai_probe.inventory import backends, common
from hw_ai_probe.inventory.backends import cuda, directml, metal, openvino, rocm, vulkan

SMI = '0, Fake Discrete 8G, 8188, 555.10, 8.9\n'


def ctx(system='Linux', run_cmd=None, modules=None, find=None):
    return common.Ctx(system=system, run_cmd=run_cmd or (lambda c, timeout=60: None), import_module=lambda n: (modules or {}).get(n), find=find or (lambda n: None))


def test_cuda_reads_the_query_tool():
    cmds = []
    def run_cmd(cmd, timeout=60): cmds.append(cmd); return SMI
    r = cuda.detect(ctx(run_cmd=run_cmd, find=lambda n: '/x/' + n))
    assert cmds[0][1].startswith('--query-gpu=') and len(r) == 1
    assert r[0]['name'] == 'Fake Discrete 8G' and r[0]['memory_mb'] == 8188 and r[0]['driver_version'] == '555.10' and r[0]['type'] == 'gpu'
    assert r[0]['backend'] == {'name': 'cuda', 'index': 0} and r[0]['instructions'] == ['sm_89']
    assert r[0]['precisions'] == ['fp32', 'fp16', 'bf16', 'int8', 'fp8']


def test_cuda_retries_without_the_capability_field():
    def run_cmd(cmd, timeout=60): return None if 'compute_cap' in cmd[1] else '0, Old GPU, 4096, 470.1\n'
    r = cuda.detect(ctx(run_cmd=run_cmd, find=lambda n: '/x/' + n), attributes=lambda: {})
    assert r[0]['name'] == 'Old GPU' and r[0]['instructions'] == [] and r[0]['precisions'] == ['fp32']


def test_cuda_takes_the_capability_from_the_driver_when_the_tool_has_no_field():
    """the nvidia-smi of driver 369.09 (GeForce GT 740M) has no compute_cap: the card came out with no instructions, while the
    declared TOPS of the same plugin already read 3.5 from the driver API. The capability comes from there, matched by PCI order
    (nvidia-smi numbers by PCI order, the driver puts the fastest card first)"""
    A = cuda.ATTRIBUTES
    def run_cmd(cmd, timeout=60): return None if 'compute_cap' in cmd[1] else '0, Card A, 2048, 369.09\n1, Card B, 4096, 369.09\n'
    driver = {0: {A['cc_major']: 6, A['cc_minor']: 1, A['pci_domain']: 0, A['pci_bus']: 9, A['pci_device']: 0},      # fastest, later on PCI
              1: {A['cc_major']: 3, A['cc_minor']: 5, A['pci_domain']: 0, A['pci_bus']: 8, A['pci_device']: 0}}
    r = cuda.detect(ctx(run_cmd=run_cmd, find=lambda n: '/x/' + n), attributes=lambda: driver)
    assert [x['instructions'] for x in r] == [['sm_35'], ['sm_61']]
    assert r[0]['precisions'] == ['fp32'] and r[1]['precisions'] == ['fp32', 'fp16', 'int8']


def test_cuda_finds_the_tool_of_older_drivers_outside_path(monkeypatch):
    """drivers before the DCH ones (369.09, GeForce GT 740M) install nvidia-smi in Program Files\\NVIDIA Corporation\\NVSMI, outside
    PATH and System32: the card had no cuda backend and its hint asked to install the driver it already had"""
    import os
    monkeypatch.setenv('ProgramW6432', 'C:\\PF')
    old = os.path.join('C:\\PF', 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
    cmds = []
    def run_cmd(cmd, timeout=60): cmds.append(cmd); return None if 'compute_cap' in cmd[1] else '0, GeForce GT 740M, 2048, 369.09\n'
    r = cuda.detect(ctx(system='Windows', run_cmd=run_cmd, find=lambda n: n if n == old else None), attributes=lambda: {})
    assert r[0]['name'] == 'GeForce GT 740M' and r[0]['backend'] == {'name': 'cuda', 'index': 0} and cmds[0][0] == old
    assert cuda.detect(ctx(system='Linux', run_cmd=run_cmd, find=lambda n: n if n == old else None)) is None   # a Windows folder only


def test_cuda_disappears_without_the_tool_or_with_bad_output():
    assert cuda.detect(ctx()) is None
    assert cuda.detect(ctx(run_cmd=lambda c, timeout=60: 'garbage', find=lambda n: '/x')) is None


class FakeCore:
    PROPS = {'CPU': {'FULL_DEVICE_NAME': 'Fake CPU X1', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'INT8', 'EXPORT_IMPORT']},
             'GPU.0': {'FULL_DEVICE_NAME': 'Fake iGPU (iGPU)', 'DEVICE_TYPE': 'Type.INTEGRATED', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'FP16', 'INT8']},
             'GPU.1': {'FULL_DEVICE_NAME': 'Fake Discrete 8G (dGPU)', 'DEVICE_TYPE': 'Type.DISCRETE', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'FP16']},
             'NPU': {'FULL_DEVICE_NAME': 'Fake NPU 3'}}
    available_devices = list(PROPS)
    def get_property(self, d, p):
        if p in self.PROPS[d]: return self.PROPS[d][p]
        raise RuntimeError('no ' + p)


def test_openvino_with_a_fake_module():
    mod = types.SimpleNamespace(Core=FakeCore, __version__='2099.1')
    r = openvino.detect(ctx(modules={'openvino': mod}))
    by = {x['backend']['device']: x for x in r}
    assert set(by) == {'CPU', 'GPU.0', 'GPU.1', 'NPU'}
    assert by['CPU']['type'] == 'cpu' and by['GPU.0']['type'] == 'gpu' and by['GPU.0']['shared_memory'] is True and by['GPU.1']['shared_memory'] is False
    assert by['GPU.0']['name'] == 'Fake iGPU' and by['GPU.1']['precisions'] == ['fp32', 'fp16'] and by['NPU']['type'] == 'npu'
    assert by['CPU']['precisions'] == ['fp32', 'int8'] and by['NPU']['precisions'] == [] and by['GPU.1']['backend']['name'] == 'openvino'


def test_openvino_disappears_if_it_does_not_import_or_breaks():
    assert openvino.detect(ctx()) is None
    class Broken:
        def __init__(self): raise RuntimeError('x')
    assert openvino.detect(ctx(modules={'openvino': types.SimpleNamespace(Core=Broken)})) is None


def test_directml_only_with_the_provider():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'])
    r = directml.detect(ctx('Windows', modules={'onnxruntime': ort}))
    assert r == [{'type': 'gpu', 'name': None, 'backend': {'name': 'directml'}, 'all': True}]
    assert directml.detect(ctx('Windows', modules={'onnxruntime': types.SimpleNamespace(get_available_providers=lambda: ['CPUExecutionProvider'])})) is None
    assert directml.detect(ctx('Windows')) is None


VK = """Vulkan Instance Version: 1.3.280

Devices:
========
GPU0:
\tapiVersion         = 1.3.250
\tdriverVersion      = 555.10.0.0
\tvendorID           = 0x10de
\tdeviceID           = 0x28a0
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = Fake Discrete 8G
GPU1:
\tdriverVersion      = 1.2.3
\tvendorID           = 0x8086
\tdeviceID           = 0x7d55
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Fake iGPU
GPU2:
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe
"""


def test_vulkan_summary_ignores_software_gpu():
    r = vulkan.detect(ctx(run_cmd=lambda c, timeout=60: VK, find=lambda n: '/x/' + n))
    assert [(x['name'], x['backend'], x['shared_memory']) for x in r] == [('Fake Discrete 8G', {'name': 'vulkan', 'index': 0}, False),
                                                                          ('Fake iGPU', {'name': 'vulkan', 'index': 1}, True)]
    assert r[0]['driver_version'] == '555.10.0.0' and r[0]['model'] == 'pci:10de:28a0'
    assert vulkan.detect(ctx()) is None


def test_rocm_fake_json():
    js = '{"card0": {"Card Series": "Fake Radeon 16G", "VRAM Total Memory (B)": "17163091968"}, "system": {"Driver version": "6.1"}}'
    r = rocm.detect(ctx(run_cmd=lambda c, timeout=60: js, find=lambda n: '/x/' + n))
    assert len(r) == 1 and r[0]['name'] == 'Fake Radeon 16G' and r[0]['memory_mb'] == 16368 and r[0]['backend'] == {'name': 'rocm', 'index': 0}
    assert rocm.detect(ctx()) is None and rocm.detect(ctx(run_cmd=lambda c, timeout=60: 'not json', find=lambda n: '/x')) is None


def test_metal_only_on_macos():
    js = '{"SPDisplaysDataType": [{"sppci_model": "Fake Silicon GPU", "spdisplays_vendor": "sppci_vendor_fake", "spdisplays_mtlgpufamilysupport": "spdisplays_metal3"}]}'
    r = metal.detect(ctx('Darwin', run_cmd=lambda c, timeout=60: js, find=lambda n: '/x/' + n))
    assert r[0]['name'] == 'Fake Silicon GPU' and r[0]['backend'] == {'name': 'metal'}
    assert metal.detect(ctx('Linux', run_cmd=lambda c, timeout=60: js, find=lambda n: '/x/' + n)) is None


def test_dynamic_discovery_and_a_breaking_plugin_disappears_without_error(monkeypatch):
    names = [n for n, _ in backends.discover()]
    assert {'cuda', 'openvino', 'directml', 'vulkan', 'rocm', 'metal'} <= set(names)
    mod = types.SimpleNamespace(NAME='broken', detect=lambda c: 1 / 0)
    monkeypatch.setattr(backends, 'discover', lambda: [('broken', mod)])
    assert backends.run_all(ctx()) == []


# the backend module may live in another Python (OpenVINO in an environment of its own): HW_AI_PROBE_PYTHON_<BACKEND> says which
def test_openvino_in_another_python_by_variable(monkeypatch):
    import json
    raw_data = [{'device': d, 'name': p.get('FULL_DEVICE_NAME'), 'capabilities': p.get('OPTIMIZATION_CAPABILITIES') or [], 'device_type': p.get('DEVICE_TYPE')}
           for d, p in FakeCore.PROPS.items()]
    cmds = []
    def run_cmd(cmd, timeout=60): cmds.append(cmd); return 'some warning\n' + json.dumps(raw_data) + '\n'
    monkeypatch.setenv('HW_AI_PROBE_PYTHON_OPENVINO', '/other/python')
    r = openvino.detect(ctx(run_cmd=run_cmd))
    assert cmds[0][:3] == ['/other/python', '-I', '-c']
    by = {x['backend']['device']: x for x in r}
    assert set(by) == {'CPU', 'GPU.0', 'GPU.1', 'NPU'} and by['GPU.0']['name'] == 'Fake iGPU' and by['GPU.0']['shared_memory'] is True
    assert by['CPU']['precisions'] == ['fp32', 'int8'] and by['NPU']['type'] == 'npu'


def test_openvino_in_another_python_that_fails_disappears(monkeypatch):
    monkeypatch.setenv('HW_AI_PROBE_PYTHON_OPENVINO', '/other/python')
    assert openvino.detect(ctx(run_cmd=lambda c, timeout=60: None)) is None
    assert openvino.detect(ctx(run_cmd=lambda c, timeout=60: 'not json')) is None


# ---------------- the backend in another Python, by library configuration file or by search, for any plugin ----------------
import json, os


def test_backend_python_by_variable_config_or_search(tmp_path, monkeypatch):
    """the HW_AI_PROBE_PYTHON_<BACKEND> variable wins; then the configuration file (backend_python); then the search in the python_search
    folders (each environment is tested once: does the module import there?)"""
    for env_name, rel in (('env_a', 'Scripts/python.exe'), ('env_b', 'bin/python')):
        p = tmp_path / 'environments' / env_name / rel; p.parent.mkdir(parents=True); p.write_text('')
    py_b = str(tmp_path / 'environments' / 'env_b' / 'bin' / 'python')
    queries = []
    def run_cmd(cmd, timeout=60):
        queries.append(cmd[0]); return json.dumps({'openvino': cmd[0] == py_b, 'onnxruntime': False})
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    c = common.Ctx(system='Linux', run_cmd=run_cmd, config={'python_search': [str(tmp_path / 'environments')]})
    assert c.python_for('openvino', 'openvino') == py_b and c.python_for('directml', 'onnxruntime') is None
    assert len(queries) == 3                      # the current Python and each environment only once, for all backends
    c = common.Ctx(system='Linux', run_cmd=run_cmd, config={'backend_python': {'openvino': '/conf/python'}, 'python_search': [str(tmp_path / 'environments')]})
    assert c.python_for('openvino', 'openvino') == '/conf/python'
    monkeypatch.setenv('HW_AI_PROBE_PYTHON_OPENVINO', '/env/python')
    assert c.python_for('openvino', 'openvino') == '/env/python'


def test_openvino_in_another_python_by_config_without_variable(monkeypatch):
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    raw_data = [{'device': 'NPU', 'name': 'Fake NPU 3', 'capabilities': ['FP16', 'INT8'], 'device_type': None}]
    cmds = []
    def run_cmd(cmd, timeout=60): cmds.append(cmd); return json.dumps(raw_data)
    c = common.Ctx(system='Linux', run_cmd=run_cmd, import_module=lambda n: None, find=lambda n: None, config={'backend_python': {'openvino': '/conf/py'}})
    r = openvino.detect(c)
    assert cmds[0][0] == '/conf/py' and r[0]['type'] == 'npu' and r[0]['backend'] == {'name': 'openvino', 'device': 'NPU'}


def test_config_comes_from_the_library_file(tmp_path, monkeypatch):
    path = tmp_path / 'config.json'; path.write_text(json.dumps({'backend_python': {'openvino': '/from/file'}}), encoding='utf-8')
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(path)); monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    assert common.Ctx(system='Linux').python_for('openvino', 'openvino') == '/from/file'
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'does_not_exist.json'))
    assert common.Ctx(system='Linux', run_cmd=lambda c, timeout=60: None).python_for('openvino', 'openvino') is None


def test_each_plugin_knows_what_to_install():
    from hw_ai_probe.inventory.common import new_device
    intel_npu = new_device('npu', name='AI Boost', vendor='Intel Corporation')
    gpu_nv = new_device('gpu', name='GeForce', vendor='NVIDIA')
    assert 'OpenVINO' in openvino.hint(intel_npu) and openvino.hint(gpu_nv) is None
    assert 'nvidia-smi' in cuda.hint(gpu_nv) and cuda.hint(intel_npu) is None


# ---------------- DirectML per GPU (its index is the DXGI order), no longer 'all' ----------------
ADAPTERS = [{'index': 0, 'name': 'Fake iGPU', 'software': False}, {'index': 1, 'name': 'Fake Discrete 8G', 'software': False},
               {'index': 2, 'name': 'Basic Render', 'software': True}]


def test_directml_ties_each_index_to_its_gpu():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'])
    c = ctx(system='Windows', modules={'onnxruntime': ort}); c.dxgi = lambda: ADAPTERS
    r = directml.detect(c)
    assert r == [{'type': 'gpu', 'name': 'Fake iGPU', 'pci_slot': None, 'backend': {'name': 'directml', 'index': 0}},
                 {'type': 'gpu', 'name': 'Fake Discrete 8G', 'pci_slot': None, 'backend': {'name': 'directml', 'index': 1}}]   # the software adapter is left out


def test_directml_in_another_python(monkeypatch):
    def run_cmd(cmd, timeout=60): return 'warning\n' + json.dumps(['DmlExecutionProvider', 'CPUExecutionProvider'])
    c = common.Ctx(system='Windows', run_cmd=run_cmd, import_module=lambda n: None, find=lambda n: None, config={'backend_python': {'directml': '/conf/py'}})
    c.dxgi = lambda: ADAPTERS[:1]
    assert directml.detect(c) == [{'type': 'gpu', 'name': 'Fake iGPU', 'pci_slot': None, 'backend': {'name': 'directml', 'index': 0}}]


def test_directml_without_dxgi_applies_to_all_as_before():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider'])
    c = ctx(system='Windows', modules={'onnxruntime': ort}); c.dxgi = lambda: []
    assert directml.detect(c) == [{'type': 'gpu', 'name': None, 'backend': {'name': 'directml'}, 'all': True}]



def _run_cmd_by_module(has):
    """a fake probe that answers only for the requested modules, like the real one: {module: imports?}"""
    def run_cmd(cmd, timeout=60): return json.dumps({m: has(cmd[0], m) for m in cmd[4:]})
    return run_cmd


def test_search_probes_again_a_module_the_cache_lacks(tmp_path, monkeypatch):
    """the cache kept only the modules of the first probe (OpenVINO, DirectML): asking for torch later found the environment in the cache
    without the key and gave up, so CUDA was not measured when OpenVINO had been searched for first"""
    p = tmp_path / 'environments' / 'env' / 'bin' / 'python'; p.parent.mkdir(parents=True); p.write_text('')
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_CUDA', raising=False); monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    c = common.Ctx(system='Linux', run_cmd=_run_cmd_by_module(lambda py, m: py == str(p) and m == 'torch'),
                  config={'python_search': [str(tmp_path / 'environments')]})
    assert c.python_for('openvino', 'openvino') is None
    assert c.python_for('cuda', 'torch') == str(p)


def test_search_starts_with_the_current_python(monkeypatch):
    """whoever installs the library in the same environment as PyTorch (or OpenVINO) does not need to configure anything"""
    import sys
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_CUDA', raising=False)
    c = common.Ctx(system='Linux', run_cmd=_run_cmd_by_module(lambda py, m: py == sys.executable and m == 'torch'), config={})
    assert c.python_for('cuda', 'torch') == sys.executable


def test_every_probe_in_another_python_runs_isolated():
    """'python -c' puts the current folder on the import path — an openvino.py or torch.py there would be
    run in place of the package. Every call to another Python goes with -I (isolated)."""
    import json
    from hw_ai_probe.inventory import common
    seen_items = []
    def run_cmd(cmd, timeout=60): seen_items.append(cmd); return json.dumps({'openvino': True, 'ok': True})
    c = common.Ctx(system='Windows', run_cmd=run_cmd, config={'backend_python': {}, 'python_search': []})
    c.config = {'python_search': []}
    import os
    os.environ['HW_AI_PROBE_PYTHON_TEST'] = 'C:/py/python.exe'
    try:
        c.in_other_python('test', 'openvino', 'print(1)')
        c._accepts('C:/py/python.exe', 'test', ('print(1)', lambda d: True))
    finally: del os.environ['HW_AI_PROBE_PYTHON_TEST']
    pythons = [x for x in seen_items if x and x[0].endswith('python.exe')]
    assert pythons and all(x[1] == '-I' for x in pythons), pythons


def test_the_driver_attributes_are_read_once_per_process(monkeypatch):
    """on a hybrid laptop (GeForce GT 740M, driver 425.31) the card powers down a few seconds after cuInit, and the clock
    attributes then answer CUDA_ERROR_UNKNOWN: the inventory read them, and get capability, seconds later, lost the declared TOPS
    and bandwidth. The attributes are fixed: the first reading serves the rest of the process"""
    import ctypes
    calls = {'readings': 0}

    def fn(f):
        return f                                       # a plain function takes the argtypes/restype ctypes assigns
    asleep = lambda: calls['readings'] > 1

    def get_attribute(value, attribute, dev):
        if asleep() and attribute in (cuda.ATTRIBUTES['clock_khz'], cuda.ATTRIBUTES['memory_khz']): return 999
        value._obj.value = {cuda.ATTRIBUTES['sm']: 2, cuda.ATTRIBUTES['clock_khz']: 1032500,
                            cuda.ATTRIBUTES['memory_khz']: 900000, cuda.ATTRIBUTES['bus_bits']: 64,
                            cuda.ATTRIBUTES['cc_major']: 3, cuda.ATTRIBUTES['cc_minor']: 5}.get(attribute, 0); return 0

    def init(flags): calls['readings'] += 1; return 0

    def count(n): n._obj.value = 1; return 0
    lib = types.SimpleNamespace(cuInit=fn(init), cuDeviceGetCount=fn(count), cuDeviceGet=fn(lambda d, i: 0),
                                cuDeviceGetAttribute=fn(get_attribute))
    monkeypatch.setattr(cuda, '_load_driver', lambda: lib)
    cuda._driver_attributes.cache_clear()
    try:
        first = cuda._driver_attributes()
        assert first[0][cuda.ATTRIBUTES['clock_khz']] == 1032500
        r = cuda.capability(None)
        assert r[0]['declared_fp16_tops'] == 0.79 and r[0]['declared_memory_bandwidth_gb_s'] == 14.4
        assert calls['readings'] == 1
    finally:
        cuda._driver_attributes.cache_clear()


def test_plugins_recognise_vendor_by_pci_model_or_name_when_vendor_is_missing():
    """without CIM (sandbox), vendor is None: plugins fall back to PCI vendor ID (model) or device name, while respecting an explicit other vendor"""
    from hw_ai_probe.inventory.common import new_device
    intel_model = new_device('npu', name='Accelerator', model='pci:8086:7d1d')
    intel_name = new_device('npu', name='Intel(R) AI Boost')
    other_vendor = new_device('npu', name='Intel(R) AI Boost', model='pci:8086:7d1d', vendor='OtherVendor')
    assert 'OpenVINO' in (openvino.hint(intel_model) or '') and openvino.can_measure(intel_model)
    assert 'OpenVINO' in (openvino.hint(intel_name) or '') and openvino.can_measure(intel_name)
    assert openvino.hint(other_vendor) is None and not openvino.can_measure(other_vendor)

    nv_model = new_device('gpu', name='Display', model='pci:10de:28a0')
    nv_name = new_device('gpu', name='NVIDIA GeForce RTX 4060')
    nv_other = new_device('gpu', name='NVIDIA GeForce RTX 4060', model='pci:10de:28a0', vendor='OtherVendor')
    assert 'nvidia-smi' in (cuda.hint(nv_model) or '') and cuda.can_measure(nv_model)
    assert 'nvidia-smi' in (cuda.hint(nv_name) or '') and cuda.can_measure(nv_name)
    assert cuda.hint(nv_other) is None and not cuda.can_measure(nv_other)

    amd_model = new_device('gpu', name='Display', model='pci:1002:744c')
    amd_name = new_device('gpu', name='AMD Radeon RX 7900')
    amd_other = new_device('gpu', name='AMD Radeon RX 7900', model='pci:1002:744c', vendor='OtherVendor')
    assert 'ROCm' in (rocm.hint(amd_model) or '')
    assert 'ROCm' in (rocm.hint(amd_name) or '')
    assert rocm.hint(amd_other) is None
