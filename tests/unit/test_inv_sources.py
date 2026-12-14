"""In a sandbox, PowerShell/CIM came back empty and the inventory degraded
silently (the CPU became unknown, the NPU vanished, disks empty). The inventory now says which sources failed, with the problem and the hint."""
import json
from hw_ai_probe import inventory
from hw_ai_probe.inventory import backends, common
from test_inv_collect import fake_ctx


def _sources(inv): return {w['source'] for w in inv['warnings']}


def test_no_failure_no_warning():
    inv = inventory.collect(fake_ctx())
    assert inv['warnings'] == []


def test_cim_that_does_not_answer_becomes_a_warning_with_a_hint():
    c = fake_ctx(); before = c.run_cmd
    c.run_cmd = lambda cmd, timeout=60: None if cmd[0] == 'powershell' else before(cmd, timeout)
    inv = inventory.collect(c)
    w = {x['source']: x for x in inv['warnings']}
    assert 'cim' in w and 'hint' in w['cim'] and 'WMI' in w['cim']['hint']
    assert 'memory' in set(w) and 'cpu' not in set(w)                  # memory warns; the CPU comes from the registry (no longer depends on CIM)
    json.dumps(inv)


def test_empty_cim_section_becomes_a_warning():
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['gpu'] = []; ps['disks'] = []; ps['disks_win32'] = []
    c = fake_ctx(); before = c.run_cmd; c.dxgi = lambda: []                 # no GPU in CIM or in DXGI
    c.run_cmd = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else before(cmd, timeout)
    assert {'cim.gpu', 'cim.disks'} <= _sources(inventory.collect(c))


def test_dxgi_dxcore_and_a_breaking_plugin_become_a_warning(monkeypatch):
    def breaks(): raise OSError('no access')
    c = fake_ctx(); c.dxgi = breaks; c.dxcore = breaks
    def detect(ctx): raise RuntimeError('plugin broke')
    fake = type('M', (), {'NAME': 'fake', 'detect': staticmethod(detect)})
    original = backends.discover
    monkeypatch.setattr(backends, 'discover', lambda: original() + [('fake', fake)])
    assert {'dxgi', 'dxcore', 'backend fake'} <= _sources(inventory.collect(c))


def test_get_devices_shows_warnings_on_stderr_without_changing_the_json(capsys):
    from hw_ai_probe import __main__ as main
    inv = {'devices': [common.new_device('cpu', name='x')], 'warnings': [{'source': 'cim', 'problem': 'no answer', 'hint': 'run outside a sandbox'}]}
    code = main.console(collect=lambda: inv).run(['get', 'devices', '-o', 'json']); o = capsys.readouterr()
    assert code == 0 and json.loads(o.out)[0]['name'] == 'x' and 'warning: cim: no answer' in o.err and 'run outside a sandbox' in o.err


# ---------------- without CIM, what the other system sources already know ----------------
DXGI = [{'index': 0, 'name': 'Fake Graphics', 'vendor_id': '8086', 'device_id': '7d55', 'dedicated_mb': 128, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xb'},
        {'index': 1, 'name': 'Fake Discrete 8G', 'vendor_id': '10de', 'device_id': '28a0', 'dedicated_mb': 8188, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xa'},
        {'index': 2, 'name': 'Microsoft Basic Render Driver', 'vendor_id': '1414', 'device_id': '008c', 'dedicated_mb': 0, 'shared_mb': 16000, 'software': True, 'luid': '0x0_0xs'}]
DXCORE = [{'luid': '0x0_0xa', 'name': 'Fake Discrete 8G', 'integrated': False, 'hardware': True},
          {'luid': '0x0_0xb', 'name': 'Fake Graphics', 'integrated': True, 'hardware': True},
          {'luid': '0x0_0xs', 'name': 'Microsoft Basic Render Driver', 'integrated': False, 'hardware': False},
          {'luid': '0x0_0xc', 'name': 'Fake AI Boost', 'integrated': None, 'hardware': True}]


def _without_cim():
    c = fake_ctx(); before = c.run_cmd
    c.run_cmd = lambda cmd, timeout=60: None if cmd[0] == 'powershell' else before(cmd, timeout)
    c.dxgi = lambda: DXGI; c.dxcore = lambda: DXCORE
    c.registry = lambda key, value: 'Fake CPU Ultra 7' if value == 'ProcessorNameString' else None
    return c


def test_without_cim_the_cpu_comes_from_the_registry_with_instructions():
    cpu = next(d for d in inventory.collect(_without_cim())['devices'] if d['type'] == 'cpu')
    assert cpu['name'] == 'Fake CPU Ultra 7' and cpu['identified'] is True and cpu['instructions'] == ['sse', 'avx2']


def test_without_cim_the_gpus_come_from_dxgi_and_the_npu_from_dxcore():
    inv = inventory.collect(_without_cim())
    gpus = {d['name']: d for d in inv['devices'] if d['type'] == 'gpu'}
    assert set(gpus) == {'Fake Graphics', 'Fake Discrete 8G'}                          # the software adapter is left out
    assert gpus['Fake Discrete 8G']['memory_mb'] == 8188 and gpus['Fake Discrete 8G']['model'] == 'pci:10de:28a0'
    assert gpus['Fake Graphics']['shared_memory'] is True
    npus = [d for d in inv['devices'] if d['type'] == 'npu']
    assert [n['name'] for n in npus] == ['Fake AI Boost'] and npus[0]['identified'] is True and npus[0]['raw']['luid'] == '0x0_0xc'


def test_with_cim_the_dxcore_npu_is_not_duplicated():
    """CIM calls it 'Fake(R) AI Boost' and DXCore 'Fake AI Boost': it is the same NPU"""
    c = fake_ctx(); c.dxgi = lambda: DXGI; c.dxcore = lambda: DXCORE
    npus = [d for d in inventory.collect(c)['devices'] if d['type'] == 'npu']
    assert len([n for n in npus if 'AI Boost' in n['name']]) == 1


def test_without_cim_total_memory_comes_from_the_direct_api():
    """the RAM size has a direct reading (the same as get usage): without CIM, it does not vanish"""
    c = _without_cim(); c.memory = lambda: {'memory_mb': 32213, 'memory_available_mb': 9000}
    inv = inventory.collect(c)
    assert inv['memory']['memory_mb'] == 32213 and 'memory' not in _sources(inv) and 'cim' in _sources(inv)


def test_collector_and_plugins_run_at_the_same_time(monkeypatch):
    """the collector (PowerShell) and each plugin (nvidia-smi, another Python…) wait for outside programs: in a queue they added up to ~16 s"""
    import threading
    from hw_ai_probe.inventory import windows
    collector_started, plugin_started, saw = threading.Event(), threading.Event(), {}
    original = windows.collect
    def collect(ctx):
        collector_started.set(); saw['collector'] = plugin_started.wait(3); return original(ctx)
    def detect(ctx):
        plugin_started.set(); saw['plugin'] = collector_started.wait(3); return None
    monkeypatch.setattr(windows, 'collect', collect)
    monkeypatch.setattr(backends, 'discover', lambda: [('slow', type('M', (), {'detect': staticmethod(detect)}))])
    inventory.collect(fake_ctx())
    assert saw == {'collector': True, 'plugin': True}


# ---------------- edges of the system sources ----------------
def test_cim_npu_with_another_name_in_dxcore_is_not_duplicated():
    """CIM says 'NPU Compute Accelerator Device', DXCore says 'Fake AI Boost': it is the same card (without the matching, they became two)"""
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['accel'] = [{'Name': 'NPU Compute Accelerator Device', 'Manufacturer': 'Fake', 'PNPClass': 'ComputeAccelerator',
                                                    'PNPDeviceID': 'PCI\\VEN_8086&DEV_7D1D'}]
    c = _without_cim(); before = fake_ctx().run_cmd
    c.run_cmd = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else before(cmd, timeout)
    npus = [d for d in inventory.collect(c)['devices'] if d['type'] == 'npu']
    assert [n['name'] for n in npus] == ['NPU Compute Accelerator Device']


def test_dxgi_returning_empty_becomes_a_warning():
    """every Windows lists at least the software adapter in DXGI: empty is a silent failure"""
    c = fake_ctx(); c.dxgi = lambda: []
    assert 'dxgi' in _sources(inventory.collect(c))


def test_cim_section_covered_by_another_source_does_not_warn():
    """without the memory size in CIM, the direct API fills it in; without the GPUs in CIM, DXGI lists them: the warning contradicted the result"""
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['mem_total'] = None; ps['mem_modules'] = []; ps['gpu'] = []
    c = _without_cim(); before = fake_ctx().run_cmd
    c.run_cmd = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else before(cmd, timeout)
    c.memory = lambda: {'memory_mb': 32000}
    inv = inventory.collect(c)
    assert inv['memory']['memory_mb'] == 32000 and not {'cim.memory', 'cim.gpu', 'memory'} & _sources(inv)


def test_warnings_come_out_in_stable_order():
    """the collectors run in threads: the order of the warnings cannot depend on who finishes first"""
    def breaks(): raise OSError('x')
    c = fake_ctx(); c.dxgi = breaks; c.dxcore = breaks
    sources = [w['source'] for w in inventory.collect(c)['warnings']]
    assert sources == sorted(sources)


def test_all_cim_sections_empty_with_only_registry_gpu_mem_warns_cim():
    """when WMI is blocked, PowerShell still returns a non-empty JSON with gpu_mem from the registry and empty CIM lists:
    the warning must still be 'cim' (not only 'cim.disks'), and the DXGI fallback keeps registry memory_mb and unique PCIe link"""
    ps = {'gpu': [], 'gpu_mem': [{'name': 'Fake Discrete 8G', 'mem': 8585740288}],
          'accel': [], 'mem_total': None, 'mem_modules': [], 'disks': [], 'disks_win32': [], 'audio': []}
    c = _without_cim(); c.find = lambda n: None
    c.run_cmd = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else None
    c.dxgi = lambda: [{'index': 0, 'name': 'Fake Discrete 8G', 'vendor_id': '10de', 'device_id': '28a0',
                       'dedicated_mb': 7956, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xa'}]
    c.dxcore = lambda: [{'luid': '0x0_0xa', 'name': 'Fake Discrete 8G', 'integrated': False, 'hardware': True}]
    c.pcie = lambda: {'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&2': {'max_generation': 4, 'max_lane_count': 8}}
    inv = inventory.collect(c)
    assert 'cim' in _sources(inv) and 'cim.disks' not in _sources(inv)
    gpu = next(d for d in inv['devices'] if d['name'] == 'Fake Discrete 8G')
    assert gpu['memory_mb'] == 8188 and gpu['max_pcie_generation'] == 4 and gpu['max_pcie_lane_count'] == 8


def test_without_cim_two_identical_gpus_do_not_guess_pcie_link():
    """two GPUs with the same PCI vendor:device without pnp_device_id must not guess which link belongs to which"""
    c = _without_cim(); c.find = lambda n: None
    c.dxgi = lambda: [{'index': 0, 'name': 'Twin GPU', 'vendor_id': '10de', 'device_id': '28a0',
                       'dedicated_mb': 7956, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xa'},
                      {'index': 1, 'name': 'Twin GPU', 'vendor_id': '10de', 'device_id': '28a0',
                       'dedicated_mb': 7956, 'shared_mb': 16000, 'software': False, 'luid': '0x0_0xb'}]
    c.pcie = lambda: {'PCI\\VEN_10DE&DEV_28A0\\4&1': {'max_generation': 4, 'max_lane_count': 16},
                      'PCI\\VEN_10DE&DEV_28A0\\4&2': {'max_generation': 3, 'max_lane_count': 8}}
    gpus = [d for d in inventory.collect(c)['devices'] if d['type'] == 'gpu']
    assert len(gpus) == 2 and all(g['max_pcie_generation'] is None and g['max_pcie_lane_count'] is None for g in gpus)


def test_dxcore_npu_sets_model_and_shared_memory():
    """an NPU from DXCore carries PCI model and shared_memory (from integrated or shared memory), and receives the OpenVINO hint without CIM"""
    c = _without_cim(); c.find = lambda n: None
    c.dxcore = lambda: [
        {'luid': '0x0_0xa', 'name': 'Fake Discrete 8G', 'integrated': False, 'hardware': True},
        {'luid': '0x0_0xb', 'name': 'Fake Graphics', 'integrated': True, 'hardware': True},
        {'luid': '0x0_0xc1', 'name': 'NPU Integrated Flag', 'integrated': True, 'hardware': True,
         'vendor_id': '8086', 'device_id': '7d1d', 'dedicated_mb': 0, 'shared_mb': 18361},
        {'luid': '0x0_0xc2', 'name': 'Intel(R) AI Boost', 'integrated': None, 'hardware': True,
         'vendor_id': '8086', 'device_id': '7d1d', 'dedicated_mb': 0, 'shared_mb': 18361},
        {'luid': '0x0_0xc3', 'name': 'Dedicated NPU', 'integrated': None, 'hardware': True,
         'dedicated_mb': 4096, 'shared_mb': 18361},
    ]
    npus = {d['name']: d for d in inventory.collect(c)['devices'] if d['type'] == 'npu'}
    assert npus['NPU Integrated Flag']['model'] == 'pci:8086:7d1d' and npus['NPU Integrated Flag']['shared_memory'] is True
    assert npus['Intel(R) AI Boost']['model'] == 'pci:8086:7d1d' and npus['Intel(R) AI Boost']['shared_memory'] is True
    assert 'OpenVINO' in (npus['Intel(R) AI Boost']['hint'] or '')
    assert npus['Dedicated NPU']['shared_memory'] is False


def test_a_cim_npu_takes_shared_memory_from_its_dxcore_adapter():
    """an NPU that CIM lists came out with shared_memory false, though it runs on the system RAM: DXCore says so (no dedicated
    memory, shared memory), matched by the PCI model even when the names differ. One with its own memory stays false"""
    from test_inv_windows import PS
    ps = json.loads(json.dumps(PS)); ps['accel'] = [{'Name': 'NPU Compute Accelerator Device', 'Manufacturer': 'Fake', 'PNPClass': 'ComputeAccelerator',
                                                    'PNPDeviceID': 'PCI\\VEN_8086&DEV_7D1D'}]
    def npu(dedicated_mb):
        c = _without_cim(); before = fake_ctx().run_cmd
        c.run_cmd = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else before(cmd, timeout)
        c.dxcore = lambda: DXCORE[:3] + [{'luid': '0x0_0xc', 'name': 'Fake AI Boost', 'integrated': None, 'hardware': True,
                                          'vendor_id': '8086', 'device_id': '7d1d', 'dedicated_mb': dedicated_mb, 'shared_mb': 18361}]
        return next(d for d in inventory.collect(c)['devices'] if d['type'] == 'npu')
    assert npu(0)['shared_memory'] is True
    assert npu(4096)['shared_memory'] is False
