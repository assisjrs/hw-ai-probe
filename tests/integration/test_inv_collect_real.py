"""the tests of test_inv_collect.py that read the real machine (the result varies by machine; only the shape and the check)."""
import json, os, re

from hw_ai_probe import inventory
from hw_ai_probe.inventory import common, windows
from test_inv_windows import PS, fake_registry

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def test_smoke_real_inventory_only_checks_the_shape():
    inv = inventory.collect()
    assert inv['schema'] == 'hw-ai-probe/inventory/v3' and inv['os']['system']
    kinds = {'cpu', 'gpu', 'npu', 'unknown', 'audio'}
    assert any(d['type'] == 'cpu' for d in inv['devices'])
    keys = {'id', 'type', 'identified', 'vendor', 'name', 'model', 'driver_version', 'firmware_version', 'memory_mb', 'shared_memory', 'max_pcie_generation', 'max_pcie_lane_count', 'instructions', 'precisions', 'backends', 'hint', 'raw'}
    for d in inv['devices']:
        assert set(d) == keys and d['type'] in kinds and re.fullmatch(r'[a-z]+\.\d+', d['id']) and isinstance(d['backends'], list)
    assert isinstance(inv['memory']['modules'], list) and isinstance(inv['disks'], list) and isinstance(inv['audio'], list)
    json.dumps(inv)


def test_the_real_linux_processor_is_one_and_has_a_name():
    """on 64-bit ARM /proc/cpuinfo gives no name, and the processor came out without one, or twice when OpenVINO is installed"""
    import platform, pytest
    if platform.system() != 'Linux': pytest.skip('the reading of /proc/cpuinfo is Linux-only')
    cpus = [d for d in inventory.collect()['devices'] if d['type'] == 'cpu']
    assert len(cpus) == 1 and cpus[0]['name'] and cpus[0]['name'] != 'unknown CPU', cpus


def test_real_pcie_link_only_checks_the_shape():
    """the real device manager (Windows) or nothing; each link with the generation and the lanes, integers or null"""
    import os, pytest
    if os.name != 'nt': pytest.skip('cfgmgr32 is Windows-only')
    from hw_ai_probe.inventory import windows
    links = windows.pcie_links()
    assert isinstance(links, dict)
    for pnp, l in links.items():
        assert pnp.startswith('PCI\\') and set(l) == {'generation', 'lane_count', 'max_generation', 'max_lane_count'}
        assert all(v is None or (isinstance(v, int) and v > 0) for v in l.values())
