"""Two cards of one model on one machine: which index of each runtime belongs to which device. FAKE data here."""
import copy
import json
import types

import pytest

from chip_fakes import INV, QUIET
from hw_ai_probe import ai, contract, gpu_usage, image, inventory
from hw_ai_probe.inventory import common, windows
from hw_ai_probe.inventory.backends import _video, cuda, directml, openvino, rocm, vulkan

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


# ---------------- Vulkan, OpenVINO and ROCm ----------------
SLOTS = ('0000:0a:00.0', '0000:0b:00.0')                                   # as the system says them; the runtimes list the last one first
MODEL = 'pci:8086:56a0'


def _cards(names=('Fake Twin', 'Fake Twin'), models=(MODEL, MODEL)):
    return [common.new_device('gpu', name=n, model=m, raw={'pci_slot': s}) for n, m, s in zip(names, models, SLOTS)]


def _placed(plugin, c, cards=None):
    """what each card has of the runtime after its findings go into the inventory"""
    devs = cards or _cards()
    common.integrate(devs, plugin.detect(c))
    return [{k: v for b in d['backends'] for k, v in b.items() if k != 'name'} for d in devs]


def _ctx(run_cmd=lambda cmd, timeout=60: None, modules=None, system='Linux'):
    c = common.Ctx(system=system, run_cmd=run_cmd, find=lambda n: n, import_module=lambda n: (modules or {}).get(n))
    c.in_other_python = lambda *a, **k: None
    return c


def _vulkaninfo(addresses, asked=None):
    """a vulkaninfo with two cards of one model; addresses: the PCI address (domain, bus, device, function) of each, None when the driver
    does not say it. The summary never has it, as in the real one; asked: receives the arguments of each call"""
    def run(cmd, timeout=60):
        if asked is not None: asked.append(cmd[1:])
        out = 'Devices:\n========\n'
        for n, a in enumerate(addresses):
            fields = 'vendorID = 0x8086\n\tdeviceID = 0x56a0\n\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\tdeviceName = Fake Twin\n'
            if '--summary' in cmd: out += f'GPU{n}:\n\t{fields}'; continue
            out += f'GPU{n}:\nVkPhysicalDeviceProperties:\n---------------------------\n\t{fields}\n'
            if a: out += ('VkPhysicalDevicePCIBusInfoPropertiesEXT:\n----------------------------------------\n'
                          + ''.join(f'\t{k:<11} = {v}\n' for k, v in zip(('pciDomain', 'pciBus', 'pciDevice', 'pciFunction'), a)) + '\n')
        return out
    return run


def _openvino(infos, names=('Fake Twin (dGPU)', 'Fake Twin (dGPU)')):
    """an OpenVINO with GPU.0 and GPU.1; infos: the DEVICE_PCI_INFO of each, None when this version does not have the property"""
    class Core:
        available_devices = ['GPU.0', 'GPU.1']
        def get_property(self, device, name):
            n = int(device[-1])
            if name == 'FULL_DEVICE_NAME': return names[n]
            if name == 'DEVICE_PCI_INFO' and infos[n]: return types.SimpleNamespace(**dict(zip(('domain', 'bus', 'device', 'function'), infos[n])))
            raise RuntimeError(f'unsupported property {name}')
    return types.SimpleNamespace(Core=Core)


def _rocm(slots):
    """rocm-smi says the address only when asked with --showbus, in capital letters"""
    def run(cmd, timeout=60):
        return json.dumps({f'card{n}': {'Card Series': 'Fake Twin', **({'PCI Bus': s} if s and '--showbus' in cmd else {})} for n, s in enumerate(slots)})
    return run


def test_vulkan_openvino_and_rocm_go_to_the_card_with_their_address():
    """each runtime listed the card of bus 11 first and the system the one of bus 10: paired in order, each card had what belongs to the other"""
    swapped = [(0, 11, 0, 0), (0, 10, 0, 0)]
    assert _placed(vulkan, _ctx(_vulkaninfo(swapped))) == [{'index': 1}, {'index': 0}]
    assert _placed(openvino, _ctx(modules={'openvino': _openvino(swapped)})) == [{'device': 'GPU.1'}, {'device': 'GPU.0'}]
    assert _placed(rocm, _ctx(_rocm(('0000:0B:00.0', '0000:0A:00.0')))) == [{'index': 1}, {'index': 0}]


def test_the_openvino_of_another_python_says_the_address_too():
    """OpenVINO is usually in an environment of its own: the query that runs there is another piece of code"""
    import contextlib, io, sys
    from unittest import mock
    out = io.StringIO()
    with mock.patch.dict(sys.modules, {'openvino': _openvino([(0, 11, 0, 0), None])}), contextlib.redirect_stdout(out): exec(openvino.QUERY, {})
    c = _ctx(); c.in_other_python = lambda *a, **k: json.loads(out.getvalue().splitlines()[-1])
    assert [f.get('pci_slot') for f in openvino.detect(c)] == [SLOTS[1], None]


def test_without_the_address_the_card_of_the_runtime_is_unknown():
    """an old driver or OpenVINO does not say the address; all zeros is what OpenVINO answers when the driver does not know it"""
    assert _placed(vulkan, _ctx(_vulkaninfo([None, None]))) == [{}, {}]
    for infos in ([None, None], [(0, 0, 0, 0)] * 2): assert _placed(openvino, _ctx(modules={'openvino': _openvino(infos)})) == [{}, {}]
    assert _placed(rocm, _ctx(_rocm((None, None)))) == [{}, {}]


def test_different_cards_keep_what_they_had_without_an_address():
    """nothing changes without two identical cards, even when one name fits both"""
    names = ('Fake Arc', 'Fake Arc Pro')
    r = _placed(openvino, _ctx(modules={'openvino': _openvino([None, None], ('Fake Arc Pro', 'Arc'))}), _cards(names, (MODEL, 'pci:8086:7d55')))
    assert r == [{'device': 'GPU.1'}, {'device': 'GPU.0'}]


def test_the_long_vulkan_listing_is_asked_only_with_two_cards_of_one_model():
    """the summary is enough for every other machine, and the whole listing is slow"""
    asked = []
    vulkan.detect(_ctx(_vulkaninfo([None], asked))); assert asked == [['--summary']]
    vulkan.detect(_ctx(_vulkaninfo([None, None], asked))); assert asked[1:] == [['--summary'], []]


def test_on_windows_the_long_vulkan_listing_shares_its_console():
    """alone in its console, as when started by a program without a window, vulkaninfo keeps it open forever after the listing (not after the
    summary): it would only end at the time limit, without an answer"""
    asked = []
    slots = [f.get('pci_slot') for f in vulkan.detect(_ctx(_vulkaninfo([(0, 11, 0, 0), (0, 10, 0, 0)], asked), system='Windows'))]
    assert asked == [['--summary'], ['/c', 'call', 'vulkaninfo']] and slots == [SLOTS[1], SLOTS[0]]


@pytest.mark.parametrize('backend', ['vulkan', 'openvino'])
def test_these_runtimes_do_not_guess_the_card_of_a_benchmark(backend):
    c = _ctx(_vulkaninfo([None, None]), {'openvino': _openvino([None, None])})
    devs = _cards(); common.integrate(devs, {'vulkan': vulkan, 'openvino': openvino}[backend].detect(c)); common.assign_ids(devs)
    for d in devs: d['vendor'] = 'Intel'
    inv = copy.deepcopy(INV); inv['devices'] = devs
    assert contract.validate(inv, 'inventory') == []
    def never(*a): raise AssertionError('it measured a card without knowing which one')
    r = ai.measure(inv, ctx=object(), devices=['gpu.0'], meters={backend: never}, declared_from=lambda i: [], measure_hints={}, backends=[backend], **QUIET)
    assert 'does not say which card' in r['devices'][0]['problem'] and not r['checked']
