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


def test_a_runtime_does_not_change_the_cpu_shared_memory():
    """OpenVINO calls the CPU 'INTEGRATED': cpu.0 went from shared_memory false to true just because a runtime was installed.
    The field says whether a GPU or NPU uses system memory instead of its own; for the CPU it stays what the system collector says"""
    devs = [new_device('cpu', name='Fake CPU X1'), new_device('gpu', name='Fake iGPU')]
    common.integrate(devs, [{'type': 'cpu', 'name': 'Fake CPU X1', 'shared_memory': True, 'backend': {'name': 'openvino', 'device': 'CPU'}},
                            {'type': 'gpu', 'name': 'Fake iGPU', 'shared_memory': True, 'backend': {'name': 'openvino', 'device': 'GPU.0'}}])
    assert devs[0]['shared_memory'] is False and devs[0]['backends'] and devs[1]['shared_memory'] is True


def test_the_only_cpu_is_the_one_a_runtime_lists_whatever_name_it_gives():
    """each runtime names the processor its own way: with other words, the same chip was listed twice"""
    devs = [new_device('cpu', name='Neoverse-N2')]
    common.integrate(devs, [{'type': 'cpu', 'name': 'ARM (0xd49)', 'backend': {'name': 'openvino', 'device': 'CPU'}},
                            {'type': 'cpu', 'name': 'Other words', 'backend': {'name': 'x', 'index': 0}}])
    assert [d['name'] for d in devs] == ['Neoverse-N2'] and [b['name'] for b in devs[0]['backends']] == ['openvino', 'x']


def test_a_cpu_the_system_did_not_identify_takes_the_name_of_the_runtime():
    """the name of the basic data is a guess ('unknown CPU'); the CPU stays not identified, so that the inventory still warns that
    the system gave only the basic data"""
    devs = [new_device('cpu', name='unknown CPU', identified=False)]
    common.integrate(devs, [{'type': 'cpu', 'name': 'Fake CPU X1', 'backend': {'name': 'openvino', 'device': 'CPU'}}])
    assert [(d['name'], d['identified'], len(d['backends'])) for d in devs] == [('Fake CPU X1', False, 1)]


def test_two_cpus_are_still_told_apart_by_name():
    devs = [new_device('cpu', name='A'), new_device('cpu', name='B')]
    common.integrate(devs, [{'type': 'cpu', 'name': 'B', 'backend': {'name': 'x'}}, {'type': 'cpu', 'name': 'C', 'backend': {'name': 'y'}}])
    assert [(d['name'], len(d['backends'])) for d in devs] == [('A', 0), ('B', 1), ('C', 1)]


def test_integrate_two_identical_ones_consumes_one_at_a_time():
    """each card has the runtime once; which index is of which is not known without the PCI address (ADR-0044)"""
    devs = [new_device('gpu', name='Twin'), new_device('gpu', name='Twin')]
    common.integrate(devs, [{'type': 'gpu', 'name': 'Twin', 'backend': {'name': 'x', 'index': 0}},
                          {'type': 'gpu', 'name': 'Twin', 'backend': {'name': 'x', 'index': 1}}])
    assert [d['backends'] for d in devs] == [[{'name': 'x'}], [{'name': 'x'}]]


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


# ---------------- the runtimes' own telemetry (ADR-0023) ----------------
def test_a_backend_python_runs_with_the_telemetry_of_its_runtime_off(monkeypatch):
    """importing OpenVINO sends usage events to an analytics server: every Python the library runs (probes, queries, measurements)
    gets the opt-out variables the plugins declare (QUIET_ENV), so a 100% offline library does not make its runtimes go online"""
    import types
    monkeypatch.delenv('OPENVINO_TELEMETRY_OPTOUT', raising=False)
    seen = []
    monkeypatch.setattr(common.subprocess, 'run', lambda cmd, **kw: seen.append(kw.get('env')) or types.SimpleNamespace(stdout='ok', returncode=0))
    assert common._default_run_cmd(['py', '-I', '-c', 'pass']) == 'ok'
    assert seen[0]['OPENVINO_TELEMETRY_OPTOUT'] == '1' and seen[0]['PATH'] == common.os.environ.get('PATH')


def test_a_telemetry_choice_already_in_the_environment_is_kept(monkeypatch):
    """whoever set the variable themselves keeps their choice: the library only fills what is not set"""
    import types
    monkeypatch.setenv('OPENVINO_TELEMETRY_OPTOUT', '0')
    seen = []
    monkeypatch.setattr(common.subprocess, 'run', lambda cmd, **kw: seen.append(kw.get('env')) or types.SimpleNamespace(stdout='', returncode=0))
    common._default_run_cmd(['py'])
    assert seen[0]['OPENVINO_TELEMETRY_OPTOUT'] == '0'


def test_a_runtime_imported_here_has_its_telemetry_off_before_the_import(monkeypatch):
    """the runtime reads the variable when it is imported: in this process, it must be set before"""
    import importlib
    monkeypatch.setenv('OPENVINO_TELEMETRY_OPTOUT', 'x'); monkeypatch.delenv('OPENVINO_TELEMETRY_OPTOUT')   # undone after the test
    at_import, real_import = [], importlib.import_module

    def import_module(name):                          # only the runtime is faked: the plugins still load for real
        if name != 'fake_runtime': return real_import(name)
        at_import.append(common.os.environ.get('OPENVINO_TELEMETRY_OPTOUT')); return object()
    monkeypatch.setattr(importlib, 'import_module', import_module)
    assert common._default_import('fake_runtime') is not None
    assert at_import == ['1']


def test_the_telemetry_variables_come_from_the_plugins():
    """the core names no runtime: each plugin declares its own opt-out. ONNX Runtime sends usage data on Linux too, and it
    starts when imported, before its disable_telemetry_events() can be called: only the variable covers the inventory probe"""
    from hw_ai_probe.inventory.backends import directml, openvino
    assert openvino.QUIET_ENV == {'OPENVINO_TELEMETRY_OPTOUT': '1'}
    assert directml.QUIET_ENV == {'ORT_DISABLE_TELEMETRY': '1'}
    assert common.quiet_env() == {'OPENVINO_TELEMETRY_OPTOUT': '1', 'ORT_DISABLE_TELEMETRY': '1'}


# ---------------- importing the runtimes in this process ----------------
def _most_imports_at_once(monkeypatch, *calls):
    """runs the calls in threads, each importing something slow, and gives how many imports were running at the same time"""
    import importlib, threading, time
    running, most, real_import, guard = [], [], importlib.import_module, threading.Lock()

    def import_module(name, *a):                      # the library's own plugins still load for real
        if name.startswith('hw_ai_probe'): return real_import(name, *a)
        with guard: running.append(name); most.append(len(running))
        time.sleep(0.05)
        with guard: running.remove(name)
        raise ImportError(name)
    monkeypatch.setattr(importlib, 'import_module', import_module)
    for name in common.quiet_env(): monkeypatch.setenv(name, '1')      # the import sets them: undone after the test
    threads = [threading.Thread(target=c) for c in calls]
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(most) >= len(calls)                    # every call did import something
    return max(most)


def test_two_runtimes_are_never_imported_at_the_same_time(monkeypatch):
    """the plugins run in threads, and OpenVINO and ONNX Runtime both import NumPy, by different modules of it: at the same time, one
    sees NumPy half loaded and both fail ("cannot load module more than once per process")"""
    assert _most_imports_at_once(monkeypatch, lambda: common._default_import('fake_a'), lambda: common._default_import('fake_b')) == 1


def test_numpy_is_not_read_for_the_instructions_while_a_runtime_is_imported(monkeypatch):
    """the Windows collector reads the CPU instructions from NumPy while the plugins import the runtimes that load NumPy too"""
    from hw_ai_probe.inventory import instructions
    assert _most_imports_at_once(monkeypatch, lambda: common._default_import('fake_a'), instructions.from_numpy) == 1


def test_a_gpu_with_only_a_bandwidth_runtime_is_told_what_gives_it_tops_and_a_score():
    """the Arc with only Vulkan had no hint in get devices: Vulkan lists it and measures its bandwidth only (ADR-0024), so nothing
    said that OpenVINO or DirectML would give it TOPS and a score. The hint comes from the plugins that can measure that chip's
    compute (no vendor words here); its backends stay as they are. A GPU with a compute runtime needs no hint"""
    from hw_ai_probe.inventory import backends
    def gpu(vendor, *names):
        d = common.new_device('gpu', name='GPU', vendor=vendor)
        d['backends'] = [{'name': n, 'index': 0} for n in names]
        return d
    intel, nvidia, both = gpu('Intel Corporation', 'vulkan'), gpu('NVIDIA', 'vulkan'), gpu('Intel Corporation', 'openvino', 'vulkan')
    common.give_hints([intel, nvidia, both], backends.discover())
    assert 'TOPS' in intel['hint'] and 'score' in intel['hint'] and 'openvino' in intel['hint'] and 'cuda' not in intel['hint']
    assert 'cuda' in nvidia['hint'] and 'openvino' not in nvidia['hint']
    assert intel['backends'] == [{'name': 'vulkan', 'index': 0}] and both['hint'] is None
