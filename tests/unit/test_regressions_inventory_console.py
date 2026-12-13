"""Regressions of inventory and console defects (each test fails without the fix)."""
import json, os, sys, types

import pytest

from hw_ai_probe import sentinel as s, usage
from hw_ai_probe.inventory import common, windows
from hw_ai_probe.inventory.backends import directml
from hw_ai_probe.inventory.common import new_device

import test_inv_windows as tw


# ---------------- 3. the integrated GPU through DXCore (the system signal), the 512 MB threshold only without it ----------------
def _ctx_windows(gpus, dxgi, dxcore):
    c = tw.ctx(dict(tw.PS, gpu=gpus, gpu_mem=[])); c.dxgi = lambda: dxgi; c.dxcore = lambda: dxcore; return c


def test_apu_with_reserved_memory_is_integrated_by_dxcore_and_does_not_jump_ahead():
    gpus = [{'Name': 'Fake APU', 'AdapterCompatibility': 'V', 'DriverVersion': '1', 'AdapterRAM': 4294967295, 'PNPDeviceID': 'PCI\\VEN_1002&DEV_1111&X'},
            {'Name': 'Fake Discrete 4G', 'AdapterCompatibility': 'V', 'DriverVersion': '1', 'AdapterRAM': 4294967295, 'PNPDeviceID': 'PCI\\VEN_10DE&DEV_2222&X'}]
    dxgi = [{'index': 0, 'name': 'Fake APU', 'vendor_id': '1002', 'device_id': '1111', 'dedicated_mb': 4096, 'shared_mb': 16000, 'software': False, 'luid': 'l1'},
            {'index': 1, 'name': 'Fake Discrete 4G', 'vendor_id': '10de', 'device_id': '2222', 'dedicated_mb': 4000, 'shared_mb': 16000, 'software': False, 'luid': 'l2'}]
    dxcore = [{'luid': 'l1', 'name': 'Fake APU', 'integrated': True, 'hardware': True}, {'luid': 'l2', 'name': 'Fake Discrete 4G', 'integrated': False, 'hardware': True}]
    devs = windows.collect(_ctx_windows(gpus, dxgi, dxcore))['devices']; common.assign_ids(devs)
    g = {d['name']: d for d in devs if d['type'] == 'gpu'}
    assert g['Fake APU']['shared_memory'] is True and g['Fake Discrete 4G']['id'] == 'gpu.0'


def test_two_identical_gpus_each_get_their_own_dxgi_index():
    same = {'Name': 'Twin', 'AdapterCompatibility': 'V', 'DriverVersion': '1', 'AdapterRAM': 4294967295, 'PNPDeviceID': 'PCI\\VEN_10DE&DEV_2222&X'}
    dxgi = [{'index': i, 'name': 'Twin', 'vendor_id': '10de', 'device_id': '2222', 'dedicated_mb': 8000, 'shared_mb': 1, 'software': False, 'luid': f'l{i}'}
            for i in (0, 1)]
    devs = windows.collect(_ctx_windows([same, dict(same)], dxgi, []))['devices']
    assert sorted(d['raw']['dxgi_index'] for d in devs if d['type'] == 'gpu') == [0, 1]


# ---------------- 4. the DirectML finding matches by model (PCI ids), it does not create a phantom GPU ----------------
def test_finding_matches_by_model_even_with_a_different_name():
    devs = [new_device('gpu', name='Fake Discrete (WMI name)', model='pci:10de:2222')]
    common.integrate(devs, [{'type': 'gpu', 'name': 'Fake Discrete DXGI name', 'model': 'pci:10de:2222', 'backend': {'name': 'directml', 'index': 1}}])
    assert len(devs) == 1 and devs[0]['backends'] == [{'name': 'directml', 'index': 1}]


def test_directml_carries_the_model_of_each_adapter():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider'])
    c = common.Ctx(system='Windows', run_cmd=lambda c, timeout=60: None, import_module=lambda n: ort if n == 'onnxruntime' else None, find=lambda n: None, config={})
    c.dxgi = lambda: [{'index': 0, 'name': 'G', 'vendor_id': '10de', 'device_id': '2222', 'software': False}]
    assert directml.detect(c) == [{'type': 'gpu', 'name': 'G', 'model': 'pci:10de:2222', 'backend': {'name': 'directml', 'index': 0}}]


# ---------------- 5. the backend in another Python by CAPABILITY, not only by module name ----------------
def test_onnxruntime_without_directml_here_looks_in_another_python(tmp_path):
    for env_name in ('a_cpu', 'b_dml'):
        p = tmp_path / env_name / 'Scripts' / 'python.exe'; p.parent.mkdir(parents=True); p.write_text('')
    py_dml = str(tmp_path / 'b_dml' / 'Scripts' / 'python.exe')
    def run_cmd(cmd, timeout=60):
        if cmd[3] == common.PROBE: return json.dumps({m: True for m in cmd[4:]})        # [py, '-I', '-c', PROBE, modules...]                  # both environments have the module
        return json.dumps(['DmlExecutionProvider'] if cmd[0] == py_dml else ['CPUExecutionProvider'])
    ort_cpu = types.SimpleNamespace(get_available_providers=lambda: ['CPUExecutionProvider'])
    c = common.Ctx(system='Windows', run_cmd=run_cmd, import_module=lambda n: ort_cpu if n == 'onnxruntime' else None, find=lambda n: None,
                  config={'python_search': [str(tmp_path)]})
    c.dxgi = lambda: [{'index': 0, 'name': 'G', 'vendor_id': '10de', 'device_id': '2222', 'software': False}]
    assert directml.detect(c)[0]['backend'] == {'name': 'directml', 'index': 0}


def test_the_probed_modules_come_from_the_plugins():
    assert {'openvino', 'onnxruntime'} <= set(common.probed_modules())


# ---------------- 6. the get usage ids count every adapter, not only those with a counter ----------------
def test_usage_ids_equal_the_inventory_ones_even_without_a_counter():
    dxgi = [{'index': 0, 'name': 'Small', 'luid': 'l1', 'dedicated_mb': 4000, 'shared_mb': 1, 'software': False},
            {'index': 1, 'name': 'Large', 'luid': 'l2', 'dedicated_mb': 12000, 'shared_mb': 1, 'software': False}]
    adapt = {'l1': {'utilization_pct': 5.0, 'memory_used_mb': 1, 'shared_memory_used_mb': 0, 'neural': False},
             'l3': {'utilization_pct': 1.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 2, 'neural': True}}
    d = usage.devices(adapt, dxgi, [{'luid': 'l3', 'name': 'Fake NPU', 'integrated': False, 'hardware': True}])
    assert [(x['device'], x['name'], x['utilization_pct']) for x in d] == [('gpu.0', 'Large', None), ('gpu.1', 'Small', 5.0), ('npu.0', 'Fake NPU', 1.0)]   # no counter: unknown


# ---------------- 7. 'lost' does not beat a recent heartbeat; a reused pid does not fool it ----------------
def test_a_recent_heartbeat_holds_back_lost(tmp_path):
    log = str(tmp_path / 'r.jsonl')
    s._write(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'r', 'event': 'start', 'pid': 1})
    s._write(log, {'event_at': '2026-12-11T10:04:50+00:00', 'run': 'r', 'event': 'heartbeat'})
    r = s.health(log, now=s._t('2026-12-11T10:05:00+00:00'), alive=lambda pid, start=None: False)[0]
    assert r['status'] == 'running'                                         # 10 s ago: the grandchildren still write


def test_a_reused_pid_is_not_the_same_process(tmp_path):
    log = str(tmp_path / 'r.jsonl')
    s._write(log, {'event_at': '2026-12-11T10:00:00Z', 'run': 'r', 'event': 'start', 'pid': 7, 'pid_started_at': '1970-01-01T00:16:40Z'})
    calls = []
    s.health(log, now=s._t('2026-12-11T10:05:00+00:00'), alive=lambda pid, start=None: calls.append((pid, start)) or True)
    assert calls == [(7, 1000.0)]


def test_a_live_process_checks_the_time_the_process_started():
    start = s.process_start(os.getpid())
    assert start and s.process_alive(os.getpid(), start) is True and s.process_alive(os.getpid(), start - 3600) is False


def test_the_start_records_the_process_time(tmp_path):
    log = str(tmp_path / 'r.jsonl')
    with s.Run(log, 'a'): pass
    assert s._t(s.events(log)[0]['pid_started_at']) == pytest.approx(s.process_start(os.getpid()), abs=1)


# ---------------- 9. console errors without the user folder ----------------
def test_console_error_does_not_show_the_user_folder(capsys, tmp_path, monkeypatch):
    from hw_ai_probe import __main__ as main
    home_dir = os.path.expanduser('~'); monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'c.json'))
    exit_code = main.console(collect=lambda: {}).run(['set', 'backend-python', 'openvino', os.path.join(home_dir, 'no', 'python.exe')])
    err = capsys.readouterr().err
    assert exit_code == 2 and 'python not found' in err and home_dir.lower() not in err.lower()


# ---------------- 10. set python-search --add does not erase the folders that were already there ----------------
def test_python_search_add_accumulates_without_repeating(capsys, tmp_path, monkeypatch):
    from hw_ai_probe import __main__ as main
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'c.json'))
    a, b = tmp_path / 'a', tmp_path / 'b'; a.mkdir(); b.mkdir()
    con = main.console(collect=lambda: {})
    con.run(['set', 'python-search', str(a)]); con.run(['set', 'python-search', str(b), '--add']); con.run(['set', 'python-search', str(a), '--add'])
    assert common.read_config()['python_search'] == [str(a), str(b)]
