"""Two cards of one model on one machine: which index of each runtime belongs to which device. FAKE data here."""
import copy

import pytest

from chip_fakes import INV, QUIET
from hw_ai_probe import ai, contract, gpu_usage, image, inventory
from hw_ai_probe.inventory import common, windows
from hw_ai_probe.inventory.backends import _video, cuda, directml

import test_inv_windows as tw

PNP = ['PCI\\VEN_10DE&DEV_2222&SUBSYS_1&REV_A1\\' + x for x in ('B', 'A')]            # CIM lists the card of bus 2 first
LOCATION = {PNP[0]: 'PCI bus 2, device 0, function 0', PNP[1]: 'PCI bus 1, device 0, function 0'}
SMI = '0, Fake Twin, 8188, 580.1, 8.9, 00000000:01:00.0\n1, Fake Twin, 8188, 580.1, 8.9, 00000000:02:00.0\n'


def _twins(slots=('0000:01:00.0', '0000:02:00.0'), location=LOCATION, cim=True):
    """the GPUs of a Windows with two identical cards, CUDA and DirectML. slots: the address of each DXGI adapter; location: what the
    registry says of each card; cim: False when the system query does not answer (the GPUs come from DXGI)"""
    card = {'Name': 'Fake Twin', 'AdapterCompatibility': 'NVIDIA', 'DriverVersion': '1', 'AdapterRAM': 4294967295}
    c = tw.ctx(dict(tw.PS, gpu=[{**card, 'PNPDeviceID': p} for p in PNP] if cim else [], gpu_mem=[]))
    c.dxgi = lambda: [{'index': i, 'name': 'Fake Twin', 'vendor_id': '10de', 'device_id': '2222', 'dedicated_mb': 8000, 'shared_mb': 1,
                       'software': False, 'luid': f'l{i}', 'pci_slot': s} for i, s in enumerate(slots)]
    registry, query = c.registry, c.run_cmd
    c.registry = lambda key, value: next((t for p, t in location.items() if key.endswith(p)), None) if value == 'LocationInformation' else registry(key, value)
    c.run_cmd = lambda cmd, timeout=60: SMI if 'nvidia-smi' in cmd[0] else query(cmd, timeout)
    c.find = lambda n: n
    c.import_module = lambda n: type('M', (), {'get_available_providers': staticmethod(lambda: [directml.PROVIDER])}) if n == 'onnxruntime' else None
    devs = windows.collect(c)['devices']
    common.integrate(devs, cuda.detect(c) + directml.detect(c)); common.assign_ids(devs)
    return [d for d in devs if d['type'] == 'gpu']


def _index(d, backend): return next(b for b in d['backends'] if b['name'] == backend).get('index', 'unknown')


def test_each_index_goes_to_the_card_with_its_pci_address():
    """the system listed the card of bus 2 first and the runtimes the one of bus 1: paired in order, gpu.0 had the index of gpu.1,
    and a benchmark of one card ran on the other"""
    for cim in (True, False):
        found = [(d['id'], d['raw']['pci_slot'], _index(d, 'cuda'), _index(d, 'directml')) for d in _twins(cim=cim)]
        assert found == [('gpu.0', '0000:01:00.0', 0, 0), ('gpu.1', '0000:02:00.0', 1, 1)]
    assert [(_index(d, 'cuda'), _index(d, 'directml'), d['raw']['dxgi_index']) for d in _twins(slots=('0000:02:00.0', '0000:01:00.0'))] == [(0, 1, 1), (1, 0, 0)]


def test_an_index_that_may_be_of_the_other_card_is_unknown():
    """no address from the system: the runtimes are there, without saying which index is of which card"""
    gpus = _twins(slots=(None, None), location={})
    assert [(_index(d, 'cuda'), _index(d, 'directml'), 'dxgi_index' in d['raw']) for d in gpus] == [('unknown', 'unknown', False)] * 2
    inv = {**INV, 'devices': gpus}
    assert contract.validate(inv, 'inventory') == [] and gpu_usage._device_ids(inv) == {}


def test_one_card_needs_no_address():
    """the single card of its model has its index even when nothing says the address, also beside one whose name contains its own"""
    devs = [common.new_device('gpu', name='Fake Twin Ti'), common.new_device('gpu', name='Fake Twin')]
    common.integrate(devs, [{'type': 'gpu', 'name': 'Fake Twin', 'pci_slot': None, 'backend': {'name': 'cuda', 'index': 0}},
                            {'type': 'gpu', 'name': 'Fake Twin Ti', 'pci_slot': None, 'backend': {'name': 'cuda', 'index': 1}}])
    assert [_index(d, 'cuda') for d in devs] == [1, 0]


@pytest.mark.parametrize('backend', ['cuda', 'directml'])
def test_a_benchmark_does_not_guess_which_card_to_measure(backend):
    """the card without an index is not measured, and the row says why; a guess would give the numbers of the other card"""
    inv = copy.deepcopy(INV); inv['devices'] = _twins(slots=(None, None), location={})
    def never(*a): raise AssertionError('it measured a card without knowing which one')
    r = ai.measure(inv, ctx=object(), devices=['gpu.0'], meters={backend: never}, declared_from=lambda i: [], measure_hints={}, backends=[backend], **QUIET)
    assert 'does not say which card' in r['devices'][0]['problem'] and 'disable' in r['devices'][0]['hint'] and not r['checked']


def test_a_job_and_a_video_do_not_guess_either():
    inv = copy.deepcopy(INV); inv['devices'] = _twins(slots=(None, None), location={})
    r = image.measure(inv, None, ['gpu.0'], **QUIET)
    assert 'does not say which card' in r['devices'][0]['problem'] and contract.validate(r, 'run benchmark image') == []
    a, b = inv['devices']
    assert _video.engine(a, 'Windows', devices=[a, b]) == _video.SEVERAL
    assert _video.engine(a, 'Windows', devices=[a])['backend'] == 'nvenc'                           # the only one: ffmpeg opens it
