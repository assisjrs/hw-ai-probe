"""The PCIe link of each card: the generation and the lanes. The maximum in the inventory, the current one in
get usage (it drops at idle, to save power). It decides how long loading a model takes and how much offload hurts. System sources,
no manufacturer: on Windows the device manager (cfgmgr32), on Linux /sys. FAKE data here."""
import json

from hw_ai_probe import contract, inventory, usage
from hw_ai_probe.inventory import common, linux, windows

PNP_CARD = 'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&2'
LINKS = {PNP_CARD.upper(): {'generation': 4, 'lane_count': 8, 'max_generation': 4, 'max_lane_count': 16}}


def test_windows_the_maximum_comes_from_the_device_manager():
    from test_inv_windows import ctx
    c = ctx(); c.pcie = lambda: LINKS
    devs = {d['name']: d for d in windows.collect(c)['devices']}
    assert (devs['Fake Discrete 8G']['max_pcie_generation'], devs['Fake Discrete 8G']['max_pcie_lane_count']) == (4, 16)
    assert devs['Fake Graphics']['max_pcie_generation'] is None                      # the integrated GPU has no PCIe link


def test_linux_the_maximum_comes_from_sysfs(tmp_path):
    from test_inv_linux import build_fake_linux, writes
    c = build_fake_linux(tmp_path)
    writes(str(tmp_path), 'sys/class/drm/card1/device/max_link_speed', '16.0 GT/s PCIe\n')
    writes(str(tmp_path), 'sys/class/drm/card1/device/max_link_width', '8\n')
    g = {d['name']: d for d in linux.collect(c)['devices'] if d['type'] == 'gpu'}
    assert (g['Fake Discrete 8G']['max_pcie_generation'], g['Fake Discrete 8G']['max_pcie_lane_count']) == (4, 8)
    assert g['Fake iGPU']['max_pcie_generation'] is None


def test_the_speed_becomes_the_generation():
    assert [linux.pcie_gen(t) for t in ('2.5 GT/s PCIe', '5.0 GT/s', '8.0 GT/s PCIe', '16.0 GT/s PCIe', '32.0 GT/s PCIe', '64.0 GT/s PCIe',
                                            'Unknown', '')] == [1, 2, 3, 4, 5, 6, None, None]


def test_get_usage_on_windows_brings_the_current_link(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    dxgi = [{'index': 0, 'name': 'Fake Discrete 8G', 'vendor_id': '10de', 'device_id': '28a0', 'luid': '0x0_0xa1', 'dedicated_mb': 8188,
             'shared_mb': 1, 'software': False},
            {'index': 1, 'name': 'Fake iGPU', 'vendor_id': '8086', 'device_id': '7d55', 'luid': '0x0_0xb2', 'dedicated_mb': 128,
             'shared_mb': 1, 'software': False}]
    r = {x['device']: x for x in usage.read(counters=lambda: [], dxgi=lambda: dxgi, system='Windows', readings=lambda: [], pcie=lambda: LINKS)}
    assert (r['gpu.0']['pcie_generation'], r['gpu.0']['pcie_lane_count']) == (4, 8) and r['gpu.1']['pcie_generation'] is None
    assert r['memory']['pcie_generation'] is None and contract.validate(list(r.values()), 'get usage') == []


def test_two_identical_cards_do_not_get_each_others_link(monkeypatch):
    """with no way to tell which is which from vendor and model, the current link stays unknown (null), rather than possibly wrong"""
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    twin = {'vendor_id': '10de', 'device_id': '28a0', 'dedicated_mb': 8188, 'shared_mb': 1, 'software': False, 'name': 'Twin'}
    dxgi = [{**twin, 'index': 0, 'luid': '0x0_0xa1'}, {**twin, 'index': 1, 'luid': '0x0_0xa2'}]
    links = {PNP_CARD.upper(): LINKS[PNP_CARD.upper()], 'PCI\\VEN_10DE&DEV_28A0&SUBSYS_2&REV_A1\\4&3': LINKS[PNP_CARD.upper()]}
    r = [x for x in usage.read(counters=lambda: [], dxgi=lambda: dxgi, system='Windows', readings=lambda: [], pcie=lambda: links)
         if x['device'].startswith('gpu')]
    assert all(x['pcie_generation'] is None for x in r)


def test_get_usage_on_linux_reads_the_current_link_by_address():
    files = {'sys/bus/pci/devices/0000:01:00.0/current_link_speed': '2.5 GT/s PCIe\n',
                'sys/bus/pci/devices/0000:01:00.0/current_link_width': '1\n'}               # ':' is not valid in a folder name on Windows
    card = common.new_device('gpu', id='gpu.0', name='Fake', raw={'pci_slot': '0000:01:00.0'})
    r = {x['device']: x for x in usage.read(system='Linux', inventory=lambda: {'devices': [card]}, readings=lambda: [], cpu=lambda: {},
                                         read_sys=files.get)}
    assert (r['gpu.0']['pcie_generation'], r['gpu.0']['pcie_lane_count']) == (1, 1)        # the card at idle, or in an x1 slot


def test_linux_a_chip_without_a_pcie_link_has_no_lanes():
    """an integrated GPU (Intel HD 520) reports 'Unknown' speed and 255 lanes in sysfs: 255 is the 'no link' value, not a width;
    the lanes must be null, as the generation already is (a real link has 1, 2, 4, 8, 12, 16 or 32 lanes)"""
    files = {'d/max_link_speed': 'Unknown\n', 'd/max_link_width': '255\n'}
    assert linux.pcie_link(files.get, ['d'], 'max') == (None, None)
    files = {'d/max_link_speed': '8.0 GT/s PCIe\n', 'd/max_link_width': '4\n'}
    assert linux.pcie_link(files.get, ['d'], 'max') == (3, 4)
