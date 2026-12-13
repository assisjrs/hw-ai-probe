"""collect_inventory(): schema, integration, privacy and the only smoke test with the real hardware (the format only)."""
import json, os, re

from hw_ai_probe import inventory
from hw_ai_probe.inventory import common, windows
from test_inv_windows import PS, fake_registry

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def fake_ctx():
    def run_cmd(cmd, timeout=60):
        if cmd[0] == 'powershell': return json.dumps(PS)
        if cmd[0].endswith('nvidia-smi'): return '0, Fake Discrete 8G, 8188, 555.10, 8.9\n'
        return None
    return common.Ctx(system='Windows', run_cmd=run_cmd, find=lambda n: 'C:/x/' + n if n == 'nvidia-smi' else None, import_module=lambda n: None,
                     windows_instructions=lambda: ['sse', 'avx2'], user='jdoe', host='pc-fake', home='C:\\Users\\jdoe',
                     registry=fake_registry, cores=lambda: 6)


def test_schema_and_plugin_integration_into_the_system_devices():
    inv = inventory.collect(fake_ctx())
    assert inv['schema'] == 'hw-ai-probe/inventory/v3' and set(inv['os']) == {'system', 'release', 'machine'} and inv['os']['system'] == 'Windows'
    assert set(inv) == {'schema', 'os', 'devices', 'memory', 'disks', 'audio', 'warnings'}
    by = {d['id']: d for d in inv['devices']}
    assert by['gpu.0']['name'] == 'Fake Discrete 8G' and by['gpu.0']['memory_mb'] == 8192 and by['gpu.0']['backends'] == [{'name': 'cuda', 'index': 0}]
    assert by['gpu.1']['name'] == 'Fake Graphics' and by['cpu.0']['type'] == 'cpu' and all(d['identified'] for d in inv['devices'] if d['type'] == 'npu')
    json.dumps(inv)                                                                       # JSON-serializable


def test_without_plugins_the_inventory_comes_out_the_same_without_backends():
    c = fake_ctx(); c.find = lambda n: None
    inv = inventory.collect(c)
    assert all(d['backends'] == [] for d in inv['devices']) and len(inv['devices']) == 6


def test_output_without_user_or_computer_name():
    c = fake_ctx()
    ps = json.loads(json.dumps(PS)); ps['audio'][0]['Name'] = 'C:\\Users\\jdoe\\x on pc-fake'
    c.run_cmd = lambda cmd, timeout=60: json.dumps(ps) if cmd[0] == 'powershell' else None
    text = json.dumps(inventory.collect(c))
    assert 'jdoe' not in text and 'pc-fake' not in text and '~' in text


def test_a_system_without_a_collector_still_returns_the_schema():
    inv = inventory.collect(common.Ctx(system='Plan9', run_cmd=lambda c, timeout=60: None, find=lambda n: None, import_module=lambda n: None))
    assert inv['devices'][0]['type'] == 'cpu' and inv['disks'] == []
