"""Common inventory pieces: matching names, integrating what a plugin found, numbering ids, removing personal data (fake data)."""
from hw_ai_probe.inventory import common
from hw_ai_probe.inventory.common import new_device


def test_device_has_all_the_schema_keys():
    d = new_device('gpu', name='X')
    assert set(d) == {'id', 'type', 'identified', 'vendor', 'name', 'model', 'driver_version', 'firmware_version', 'memory_mb',
                      'shared_memory', 'max_pcie_generation', 'max_pcie_lane_count', 'instructions', 'precisions', 'backends', 'hint', 'raw'}
    assert d['identified'] is True and d['shared_memory'] is False and d['backends'] == [] and d['id'] is None and d['hint'] is None


def test_names_match_ignoring_trademark_and_suffix():
    assert common.names_match('Fake(R) Core(TM) Chip 9', 'Fake Core Chip 9')
    assert common.names_match('Fake(R) Arco(TM) Graphics (iGPU)', 'Fake(R) Arco(TM) Graphics')
    assert not common.names_match('Fake Chip 9', 'Other Chip 7')


def test_integrate_matches_by_name_and_adds_a_backend():
    devs = [new_device('gpu', name='Fake Discrete 8G', memory_mb=None), new_device('gpu', name='Fake Graphics')]
    findings = [{'type': 'gpu', 'name': 'Fake Discrete 8G', 'vendor': 'FakeCorp', 'memory_mb': 8188, 'precisions': ['fp16'],
                'backend': {'name': 'cuda', 'index': 0}}]
    common.integrate(devs, findings)
    assert len(devs) == 2 and devs[0]['memory_mb'] == 8188 and devs[0]['vendor'] == 'FakeCorp'
    assert devs[0]['backends'] == [{'name': 'cuda', 'index': 0}] and devs[0]['precisions'] == ['fp16'] and devs[1]['backends'] == []


def test_integrate_does_not_overwrite_what_the_system_gave_but_merges_lists():
    devs = [new_device('gpu', name='G', memory_mb=1000, precisions=['fp32'])]
    common.integrate(devs, [{'type': 'gpu', 'name': 'G', 'memory_mb': 2000, 'precisions': ['fp16', 'fp32'], 'backend': {'name': 'a'}}])
    assert devs[0]['memory_mb'] == 1000 and devs[0]['precisions'] == ['fp32', 'fp16']


def test_a_runtime_does_not_change_the_shared_memory_of_the_cpu():
    """OpenVINO calls its CPU device INTEGRATED: with OpenVINO installed, cpu.0 came out with shared_memory true, without it false.
    The same chip gives the same inventory whatever runtimes are installed: shared_memory tells an integrated accelerator (GPU, NPU)
    from a card with its own memory, and the CPU keeps false; a GPU still takes it from the runtime"""
    devs = [new_device('cpu', name='Fake CPU'), new_device('gpu', name='Fake iGPU')]
    common.integrate(devs, [{'type': 'cpu', 'name': 'Fake CPU', 'shared_memory': True, 'backend': {'name': 'openvino', 'device': 'CPU'}},
                            {'type': 'gpu', 'name': 'Fake iGPU', 'shared_memory': True, 'backend': {'name': 'openvino', 'device': 'GPU.0'}}])
    assert devs[0]['shared_memory'] is False and devs[0]['backends'] == [{'name': 'openvino', 'device': 'CPU'}]
    assert devs[1]['shared_memory'] is True


def test_integrate_two_identical_ones_consumes_one_at_a_time():
    devs = [new_device('gpu', name='Twin'), new_device('gpu', name='Twin')]
    common.integrate(devs, [{'type': 'gpu', 'name': 'Twin', 'backend': {'name': 'x', 'index': 0}},
                          {'type': 'gpu', 'name': 'Twin', 'backend': {'name': 'x', 'index': 1}}])
    assert [d['backends'] for d in devs] == [[{'name': 'x', 'index': 0}], [{'name': 'x', 'index': 1}]]


def test_integrate_what_the_system_did_not_list_becomes_a_new_device():
    devs = [new_device('cpu', name='C')]
    common.integrate(devs, [{'type': 'gpu', 'name': 'Ghost GPU', 'vendor': 'V', 'backend': {'name': 'vulkan', 'index': 0}}])
    assert len(devs) == 2 and devs[1]['type'] == 'gpu' and devs[1]['identified'] is True and devs[1]['backends'][0]['name'] == 'vulkan'


def test_ids_by_type_most_dedicated_memory_first_ties_by_order():
    devs = [new_device('gpu', name='integrated', shared_memory=True, memory_mb=64000), new_device('gpu', name='small', memory_mb=4000),
            new_device('gpu', name='big', memory_mb=8000), new_device('gpu', name='small2', memory_mb=4000), new_device('cpu', name='c')]
    common.assign_ids(devs)
    assert {d['name']: d['id'] for d in devs} == {'big': 'gpu.0', 'small': 'gpu.1', 'small2': 'gpu.2', 'integrated': 'gpu.3', 'c': 'cpu.0'}
    assert [d['name'] for d in devs][:2] == ['c', 'big']                                   # the list comes out sorted by type and id


def test_type_by_text():
    assert common.kind_by_text('Fake Neural Processing Unit') == 'npu'
    assert common.kind_by_text('Fake NPU 3') == 'npu'
    assert common.kind_by_text('Mystery thing') is None


def test_sanitize_removes_the_user_folder_user_and_computer():
    d = {'p': 'C:\\Users\\jdoe\\x\\y', 'q': ['/home/jdoe/a', 'machine-of-jdoe'], 'n': 3, 'h': 'PC-FAKE-01 ok'}
    out = common.sanitize(d, home='C:\\Users\\jdoe', user='jdoe', host='PC-FAKE-01')
    assert out['p'] == '~\\x\\y' and out['n'] == 3
    assert out['q'][0] == '/home/<user>/a' or out['q'][0] == '~/a' or 'jdoe' not in out['q'][0]
    assert 'jdoe' not in str(out) and 'PC-FAKE-01' not in str(out)
    assert common.sanitize('C:/Users/jdoe/z', home='C:\\Users\\jdoe', user='jdoe', host='h') == '~/z'


# 'known' used to mix "the system knows what it is" with "AI can run on it".
# Now: identified (the system said what it is) and backends (how to run AI; may be empty), with a hint on what to install when there is no backend.
def test_the_install_hint_comes_from_the_plugins_only_for_an_accelerator_without_a_backend():
    import types
    without = new_device('npu', name='Fake NPU', vendor='FakeVendor'); with_backends = new_device('gpu', name='G', backends=[{'name': 'x'}])
    cpu = new_device('cpu', name='C', vendor='FakeVendor'); other = new_device('gpu', name='Other', vendor='OtherVendor')
    p1 = types.SimpleNamespace(hint=lambda d: 'install FakeRuntime' if d['vendor'] == 'FakeVendor' else None)
    p2 = types.SimpleNamespace(hint=lambda d: None)
    common.give_hints([without, with_backends, cpu, other], [('p2', p2), ('p1', p1), ('no_hint', types.SimpleNamespace())])
    assert without['hint'] == 'install FakeRuntime' and with_backends['hint'] is None and cpu['hint'] is None and other['hint'] is None


def test_a_backend_that_does_not_measure_does_not_hide_the_install_hint():
    """an Intel Iris Xe listed only by Vulkan (which lists it, but does not measure) got no hint, and run benchmark ai then fell back
    to the generic hint, which told it to install CUDA. Only a backend that measures the chip's type stands for 'it has a backend'"""
    import types
    igpu = new_device('gpu', name='Fake iGPU', vendor='FakeVendor', backends=[{'name': 'viewer', 'index': 0}])
    card = new_device('gpu', name='Fake card', vendor='FakeVendor', backends=[{'name': 'meter', 'index': 0}])
    meter = types.SimpleNamespace(measure=lambda *a: None, MEASURED_TYPES=('gpu',),
                                  hint=lambda d: 'install FakeRT' if d['vendor'] == 'FakeVendor' else None)
    viewer = types.SimpleNamespace()
    common.give_hints([igpu], [('viewer', viewer), ('meter', meter)])
    common.give_hints([card], [('viewer', viewer), ('meter', meter)])
    assert igpu['hint'] == 'install FakeRT' and card['hint'] is None


def test_a_runtime_already_installed_does_not_ask_to_be_installed():
    """the runtime answered for another chip of the machine (it is installed) but does not list this one: OpenVINO 2026.5 lists the
    i7-4500U but not its HD Graphics 4400, and the GPU kept the hint to install OpenVINO"""
    import types
    cpu = new_device('cpu', name='C', vendor='FakeVendor', backends=[{'name': 'fakert', 'device': 'CPU'}])
    old_gpu = new_device('gpu', name='Old iGPU', vendor='FakeVendor')
    plugin = types.SimpleNamespace(hint=lambda d: 'install FakeRT, then point the library to it' if d['vendor'] == 'FakeVendor' else None)
    common.give_hints([cpu, old_gpu], [('fakert', plugin)])
    assert not old_gpu['hint'].startswith('install') and old_gpu['hint'].startswith('fakert is installed but does not list this device')


def test_identical_cards_tie_break_by_pci_order():
    """two cards with the same memory used to stay in the order the system listed them (stable, not guaranteed); now the PCI order
    breaks the tie, and memory still rules (gpu.0 is the strongest; users of the library count on that)"""
    def g(slot, mem=8192): return common.new_device('gpu', name='Twin', memory_mb=mem, raw={'pci_slot': slot})
    devs = [g('0000:03:00.0'), g('0000:01:00.0'), g('0000:02:00.0', 4096), common.new_device('gpu', name='no slot', memory_mb=8192)]
    common.assign_ids(devs)
    assert [(d['id'], d['raw'].get('pci_slot')) for d in devs] == [('gpu.0', '0000:01:00.0'), ('gpu.1', '0000:03:00.0'), ('gpu.2', None),
                                                                     ('gpu.3', '0000:02:00.0')]
