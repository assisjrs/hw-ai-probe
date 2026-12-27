"""The current usage of each accelerator and of the RAM (live monitoring, not only NVIDIA, with a CLI command). Windows: the
GPU performance counters (the Task Manager ones; they cover the iGPU and the NPU), matched with DXGI by LUID;
the NPU is the adapter with a 'neural' engine. FAKE data here."""
import json, types

from hw_ai_probe import usage

SAMPLES = [
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 30.0},
    {'c': 'utilization percentage', 'i': 'pid_11_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 25.0},   # same engine: sum
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_5_engtype_copy', 'v': 70.0},
    {'c': 'utilization percentage', 'i': 'pid_12_luid_0x00000000_0x000000b2_phys_0_eng_0_engtype_3d', 'v': 2.0},
    {'c': 'utilization percentage', 'i': 'pid_13_luid_0x00000000_0x000000c3_phys_0_eng_0_engtype_neural', 'v': 40.0},
    {'c': 'utilization percentage', 'i': 'pid_14_luid_0x00000000_0x000000d4_phys_0_eng_0_engtype_3d', 'v': 1.0},     # the software adapter
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 2048 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 100 * 1048576},
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 0},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 1378 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000c3_phys_0', 'v': 50 * 1048576}]
DXGI = [{'index': 0, 'name': 'Fake iGPU', 'luid': '0x00000000_0x000000b2', 'dedicated_mb': 128, 'shared_mb': 18000, 'software': False},
        {'index': 1, 'name': 'Fake Discrete 8G', 'luid': '0x00000000_0x000000a1', 'dedicated_mb': 7956, 'shared_mb': 18000, 'software': False},
        {'index': 2, 'name': 'Basic Render', 'luid': '0x00000000_0x000000d4', 'dedicated_mb': 0, 'shared_mb': 18000, 'software': True}]


def test_each_adapter_with_its_busiest_engine_and_memory_in_use():
    a = usage.adapters(SAMPLES)
    assert a['0x00000000_0x000000a1'] == {'utilization_pct': 70.0, 'memory_used_mb': 2048, 'shared_memory_used_mb': 100, 'neural': False}
    assert a['0x00000000_0x000000c3']['neural'] is True and a['0x00000000_0x000000c3']['utilization_pct'] == 40.0


def test_the_programs_on_one_engine_add_up():
    """each program has a sample of its own: a card kept busy by two of them showed only the last one read"""
    def on_the_3d_engine(pid, v): return {'c': 'utilization percentage', 'i': f'pid_{pid}_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': v}
    assert usage.adapters([on_the_3d_engine(10, 45.0), on_the_3d_engine(11, 30.0)])['0x00000000_0x000000a1']['utilization_pct'] == 75.0


def test_devices_with_the_generic_id_and_the_dxgi_name():
    d = usage.devices(usage.adapters(SAMPLES), DXGI)
    n = {'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None, 'commit_available_mb': None, 'commit_limit_mb': None}   # no reading: null
    assert d == [{'device': 'gpu.0', 'name': 'Fake Discrete 8G', 'utilization_pct': 70.0, 'memory_used_mb': 2048, 'shared_memory_used_mb': 100, 'memory_mb': 7956, **n},
                 {'device': 'gpu.1', 'name': 'Fake iGPU', 'utilization_pct': 2.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 1378, 'memory_mb': None, **n},
                 {'device': 'npu.0', 'name': None, 'utilization_pct': 40.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 50, 'memory_mb': None, **n}]


def test_ram_and_the_whole_reading(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 32000, 'memory_available_mb': 12000})
    r = usage.read(counters=lambda: SAMPLES, dxgi=lambda: DXGI, system='Windows', readings=lambda: [])
    assert r[0] == {'device': 'memory', 'name': 'system memory', 'utilization_pct': 62.5, 'memory_used_mb': 20000, 'shared_memory_used_mb': None, 'memory_mb': 32000,
                    'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None, 'commit_available_mb': None, 'commit_limit_mb': None}
    assert [x['device'] for x in r] == ['memory', 'cpu.0', 'gpu.0', 'gpu.1', 'npu.0']


NO_COMMIT = {'commit_limit_mb': None, 'commit_available_mb': None}              # macOS has no such limit
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            200000.
Pages inactive:                           50000.
Pages speculative:                         4000.
Pages throttled:                              0.
Pages wired down:                         90000.
Pages purgeable:                           1000.
"Translation faults":                 123456789.
"""


def test_on_macos_the_ram_comes_from_sysctl_and_vm_stat():
    """macOS has no /proc/meminfo: the total is hw.memsize and what is available is the free, inactive and speculative pages of
    vm_stat. The defect: the memory row of get usage came out null there"""
    asked = []
    def run(cmd):
        asked.append(cmd); return '8589934592\n' if cmd[0] == 'sysctl' else VM_STAT
    assert usage._memory(system='Darwin', run_cmd=run) == {'memory_mb': 8192, 'memory_available_mb': 1000, **NO_COMMIT}   # 64000 pages of 16 KiB
    assert asked == [['sysctl', '-n', 'hw.memsize'], ['vm_stat']]


def test_on_macos_a_command_that_does_not_answer_leaves_the_ram_unknown():
    assert usage._memory(system='Darwin', run_cmd=lambda cmd: None) == {'memory_mb': None, 'memory_available_mb': None, **NO_COMMIT}
    only_total = usage._memory(system='Darwin', run_cmd=lambda cmd: '8589934592' if cmd[0] == 'sysctl' else 'vm_stat: no statistics')
    assert only_total == {'memory_mb': 8192, 'memory_available_mb': None, **NO_COMMIT}


def test_without_counters_only_ram_and_also_off_windows(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1000, 'memory_available_mb': 500})
    r = usage.read(counters=lambda: [], dxgi=lambda: DXGI, system='Windows', readings=lambda: [])      # the GPUs show up, with unknown usage
    assert [x['device'] for x in r] == ['memory', 'cpu.0', 'gpu.0', 'gpu.1'] and all(x['utilization_pct'] is None for x in r[1:])
    assert [x['device'] for x in usage.read(dxgi=lambda: [], system='Linux', inventory=lambda: {'devices': []}, readings=lambda: [],
                                         cpu=lambda: {})] == ['memory', 'cpu.0']


def test_get_usage_in_the_console(capsys, monkeypatch):
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(usage, 'read', lambda **kw: [{'device': 'memory', 'name': 'system memory', 'utilization_pct': 50.0, 'memory_used_mb': 1,
                                                    'shared_memory_used_mb': None, 'memory_mb': 2}])
    code = main.console(collect=lambda: {}).run(['get', 'usage', '-o', 'json']); out = capsys.readouterr().out
    assert code == 0 and json.loads(out)[0]['device'] == 'memory'


def test_get_usage_of_a_device_that_does_not_exist_is_an_error(capsys, monkeypatch):
    """get usage gpu.9 answered '(nothing)' with exit 0, while get device gpu.9 and get capability gpu.9 say 'unknown device'.
    The same error here; a device that exists still filters"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(usage, 'read', lambda **kw: [{'device': 'memory', 'name': 'system memory'}, {'device': 'gpu.0', 'name': 'g'}])
    inv = lambda: {'devices': [{'id': 'gpu.0'}, {'id': 'npu.0'}]}
    code = main.console(collect=inv).run(['get', 'usage', 'gpu.0', '-o', 'json'])
    assert code == 0 and [x['device'] for x in json.loads(capsys.readouterr().out)] == ['gpu.0']
    code = main.console(collect=inv).run(['get', 'usage', 'gpu.0', 'gpu.9', '-o', 'json'])
    e = json.loads(capsys.readouterr().out)
    assert code == 2 and e['error'] == 'unknown device: gpu.9' and 'get devices' in e['hint']


def test_get_usage_of_a_device_with_no_reading_is_not_called_unknown(capsys, monkeypatch):
    """a device in the inventory whose usage source failed (DXGI or the NPU counters in a sandbox) is not 'unknown': it exists, its
    reading is what is missing. No row, exit 0, and a warning on stderr that says so"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(usage, 'read', lambda **kw: [{'device': 'memory', 'name': 'system memory'}])
    code = main.console(collect=lambda: {'devices': [{'id': 'npu.0'}]}).run(['get', 'usage', 'npu.0', '-o', 'json'])
    o = capsys.readouterr()
    assert code == 0 and json.loads(o.out) == [] and 'no usage reading for npu.0' in o.err


# ---------------- off Windows, the GPU through the plugins (the goal is to answer everything in a vendor-agnostic way) ----------------
def test_off_windows_each_gpu_and_npu_of_the_inventory_with_the_plugin_usage(monkeypatch):
    from hw_ai_probe.inventory import common
    inv = {'devices': [common.new_device('cpu', name='c'),
                       dict(common.new_device('gpu', name='Fake Discrete 8G', backends=[{'name': 'cuda', 'index': 0}]), id='gpu.0'),
                       dict(common.new_device('gpu', name='Fake Graphics'), id='gpu.1'),
                       dict(common.new_device('npu', name='Fake NPU'), id='npu.0')]}
    readings = [{'backend': 'cuda', 'index': 0, 'utilization_pct': 35.0, 'memory_used_mb': 2048, 'memory_mb': 8188}]
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 32000, 'memory_available_mb': 16000})
    rows = {x['device']: x for x in usage.read(system='Linux', inventory=lambda: inv, readings=lambda: readings, cpu=lambda: {})}
    assert set(rows) == {'memory', 'cpu.0', 'gpu.0', 'gpu.1', 'npu.0'}
    assert (rows['gpu.0']['utilization_pct'], rows['gpu.0']['memory_used_mb'], rows['gpu.0']['memory_mb']) == (35.0, 2048, 8188)
    assert rows['gpu.0']['name'] == 'Fake Discrete 8G'
    assert rows['gpu.1']['utilization_pct'] is None and rows['npu.0']['memory_used_mb'] is None      # it exists, but its usage is unknown


def test_the_cuda_plugin_reads_all_cards(monkeypatch):
    from hw_ai_probe.inventory.backends import cuda
    import types
    monkeypatch.setattr('subprocess.run', lambda cmd, **kw: types.SimpleNamespace(
        stdout='0, Fake A, 35, 2048, 8188, 53, 2010, 00000000:01:00.0\n1, Fake B, 0, 10, 24576, [N/A], [N/A], 00000001:0A:00.0\n'
               '2, Fake C, 0, 10, 24576, 30, 300, [N/A]\n', returncode=0))
    assert cuda.device_usage() == [
        {'backend': 'cuda', 'index': 0, 'name': 'Fake A', 'utilization_pct': 35.0, 'memory_used_mb': 2048, 'memory_mb': 8188, 'temperature_c': 53, 'clock_mhz': 2010,
         'pci_slot': '0000:01:00.0'},
        {'backend': 'cuda', 'index': 1, 'name': 'Fake B', 'utilization_pct': 0.0, 'memory_used_mb': 10, 'memory_mb': 24576, 'temperature_c': None, 'clock_mhz': None,
         'pci_slot': '0001:0a:00.0'},
        {'backend': 'cuda', 'index': 2, 'name': 'Fake C', 'utilization_pct': 0.0, 'memory_used_mb': 10, 'memory_mb': 24576, 'temperature_c': 30, 'clock_mhz': 300,
         'pci_slot': None}]


# ---------------- live temperature and clock; the CPU in get usage ----------------
CPU_WIN = [{'c': 'processor frequency', 'i': '_total', 'v': 1154.0}, {'c': '% processor performance', 'i': '_total', 'v': 173.9},
           {'c': '% processor utility', 'i': '_total', 'v': 6.0}, {'c': 'temperature', 'i': '\\_tz.tz00', 'v': 318.15},
           {'c': 'temperature', 'i': '\\_tz.tz01', 'v': 330.15}]


def test_windows_cpu_with_usage_clock_and_temperature_from_the_counters(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 32000, 'memory_available_mb': 12000})
    r = {x['device']: x for x in usage.read(counters=lambda: SAMPLES + CPU_WIN, dxgi=lambda: DXGI, system='Windows', readings=lambda: [])}
    cpu = r['cpu.0']
    assert (cpu['utilization_pct'], cpu['clock_mhz'], cpu['temperature_c']) == (6.0, 2007, 57.0)      # 1154 × 173.9%; the hottest zone
    assert r['gpu.0']['clock_mhz'] is None


def test_windows_without_a_thermal_zone_the_temperature_is_unknown(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    r = {x['device']: x for x in usage.read(counters=lambda: CPU_WIN[:3], dxgi=lambda: [], system='Windows', readings=lambda: [])}
    assert r['cpu.0']['temperature_c'] is None and r['cpu.0']['clock_mhz'] == 2007


def test_the_gpu_gets_temperature_and_clock_from_the_plugin_by_name(monkeypatch):
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    readings = [{'backend': 'cuda', 'index': 0, 'name': 'Fake Discrete 8G', 'utilization_pct': 70.0, 'memory_used_mb': 2048, 'memory_mb': 8188,
                 'temperature_c': 53, 'clock_mhz': 2010}]
    r = {x['device']: x for x in usage.read(counters=lambda: SAMPLES, dxgi=lambda: DXGI, system='Windows', readings=lambda: readings)}
    assert (r['gpu.0']['temperature_c'], r['gpu.0']['clock_mhz']) == (53, 2010) and r['gpu.1']['temperature_c'] is None


def test_on_windows_the_card_tool_says_the_cuda_load_the_counters_do_not_see(monkeypatch):
    """the GPU counters of Windows may have no engine for CUDA: a card at 98% in nvidia-smi showed 0.5% (only the copies). The higher
    of the two counts, so the graphics load the counters see is kept, and a missing reading never erases the other one"""
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    def utilization(counter, tool):
        counters = [] if counter is None else [{'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_9_engtype_copy', 'v': counter}]
        readings = [{'backend': 'cuda', 'index': 0, 'name': 'Fake Discrete 8G', 'utilization_pct': tool, 'temperature_c': 68, 'clock_mhz': 2040}]
        r = {x['device']: x for x in usage.read(counters=lambda: counters, dxgi=lambda: DXGI, system='Windows', readings=lambda: readings)}
        assert r['gpu.1']['utilization_pct'] is None                              # the reading of one card never reaches another
        return r['gpu.0']['utilization_pct']
    assert utilization(0.5, 98.0) == 98.0
    assert utilization(70.0, 8.0) == 70.0
    assert utilization(0.5, None) == 0.5
    assert utilization(None, 98.0) == 98.0


def test_linux_cpu_from_proc_cpufreq_and_hwmon(tmp_path):
    (tmp_path / 'proc').mkdir()
    for n, khz in ((0, 2000000), (1, 3000000)):
        d = tmp_path / 'sys' / 'devices' / 'system' / 'cpu' / f'cpu{n}' / 'cpufreq'; d.mkdir(parents=True)
        (d / 'scaling_cur_freq').write_text(f'{khz}\n')
    h = tmp_path / 'sys' / 'class' / 'hwmon' / 'hwmon3'; h.mkdir(parents=True)
    (h / 'name').write_text('coretemp\n'); (h / 'temp1_input').write_text('52000\n'); (h / 'temp2_input').write_text('61000\n')
    o = tmp_path / 'sys' / 'class' / 'hwmon' / 'hwmon4'; o.mkdir(parents=True)
    (o / 'name').write_text('nvme\n'); (o / 'temp1_input').write_text('70000\n')                       # not the CPU
    stats = iter(['cpu  100 0 100 800 0 0 0 0 0 0\n', 'cpu  150 0 150 900 0 0 0 0 0 0\n'])
    c = usage.linux_cpu(str(tmp_path), lambda: next(stats))
    assert c == {'utilization_pct': 50.0, 'clock_mhz': 2500, 'temperature_c': 61.0}


def test_get_usage_shows_temperature_and_clock(capsys, monkeypatch):
    from hw_ai_probe import __main__ as main, commands  # noqa: F401
    monkeypatch.setattr(usage, 'read', lambda **kw: [{'device': 'gpu.0', 'name': 'g', 'utilization_pct': 1.0, 'memory_used_mb': 1, 'shared_memory_used_mb': 0,
                                                    'memory_mb': 8, 'temperature_c': 53, 'clock_mhz': 2010}])
    main.console().run(['get', 'usage']); out = capsys.readouterr().out
    assert 'TEMPERATURE_C' in out and 'CLOCK_MHZ' in out and '2010' in out
    main.console().run(['explain', 'usage', '-o', 'json']); assert 'temperature_c' in capsys.readouterr().out


def test_explain_usage_does_not_say_memory_mb_is_the_one_of_get_devices():
    """explain said memory_mb was "the same field as in get devices", but the value differs: get usage has what the system lets
    programs use now (DXGI on Windows), get devices the physical size (8188 against 7956 MB on one card). It says so, how to get
    the free memory, and that an integrated GPU or an NPU has none of its own"""
    from hw_ai_probe import __main__ as main
    text = main.console(collect=lambda: {}).explain('usage')['fields']['memory_mb']
    assert 'the same field' not in text and 'get devices' in text
    assert 'memory_used_mb' in text and 'null' in text


# ---------------- edges of the reading ----------------
class _FakePdh:
    """the buffer changes between sizing and reading (the GPU Engine instances are per process): the 1st reading returns PDH_MORE_DATA"""
    def __init__(self): self.readings = 0
    def PdhGetFormattedCounterArrayW(self, h, fmt, size, n, buf):
        if buf is None: size._obj.value = 64 * (self.readings + 1); return usage.PDH_MORE_DATA
        self.readings += 1
        if self.readings == 1: return usage.PDH_MORE_DATA
        n._obj.value = 0; return 0


def test_pdh_repeats_the_reading_when_the_instances_change():
    pdh = _FakePdh()
    assert usage._pdh_array(pdh, None) is not None and pdh.readings == 2


TWINS = [{'index': i, 'name': 'Fake Twin', 'luid': f'0x00000000_0x000000a{i}', 'dedicated_mb': 8000, 'shared_mb': 1, 'software': False} for i in (0, 1)]
TWIN_SAMPLES = [{'c': c, 'i': f'luid_0x00000000_0x000000a{i}_phys_0{engine}', 'v': v} for i, load, mb in ((0, 90.0, 7000), (1, 5.0, 300))
                for c, engine, v in (('utilization percentage', '_eng_0_engtype_3d', load), ('dedicated usage', '', mb * 1048576))]


def _twins(monkeypatch, readings, slots, dxgi=TWINS):
    """the GPU rows of a Windows with two cards of one model: the first DXGI lists is at 90% with 7000 MB, the other at 5% with 300 MB.
    slots: the PCI address of each one, as DXGI lists them"""
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    rows = usage.read(counters=lambda: TWIN_SAMPLES, dxgi=lambda: [{**a, 'pci_slot': s} for a, s in zip(dxgi, slots)], system='Windows',
                      readings=lambda: readings)
    return [x for x in rows if x['device'].startswith('gpu')]


def _card(index, slot, load, temperature, name='Fake Twin'):
    return {'backend': 'cuda', 'index': index, 'name': name, 'pci_slot': slot, 'utilization_pct': load, 'temperature_c': temperature, 'clock_mhz': 1000 + temperature}


def test_two_identical_cards_get_their_own_reading_by_the_pci_address(monkeypatch):
    """DXGI lists the card with the monitor first, nvidia-smi goes by PCI: paired in order, each card showed the temperature, the clock
    and the load of the other. The ids follow the PCI order, like the inventory ones: gpu.0 was a different card in each command"""
    rows = _twins(monkeypatch, [_card(0, '0000:01:00.0', 6.0, 40), _card(1, '0000:02:00.0', 95.0, 80)],
                  ('0000:02:00.0', '0000:01:00.0'))
    assert [(x['device'], x['memory_used_mb'], x['utilization_pct'], x['temperature_c'], x['clock_mhz']) for x in rows] == [
        ('gpu.0', 300, 6.0, 40, 1040), ('gpu.1', 7000, 95.0, 80, 1080)]


def test_two_identical_cards_that_cannot_be_told_apart_get_no_reading(monkeypatch):
    """without the address of the cards, or of the readings, or with one address for both: null rather than possibly the other card's.
    What the counters say of each one stays"""
    readings = [_card(0, '0000:01:00.0', 99.0, 40), _card(1, '0000:02:00.0', 99.0, 80)]
    for slots, tool in (((None, None), readings), (('0000:01:00.0', '0000:01:00.0'), readings),
                        (('0000:02:00.0', '0000:01:00.0'), [{**l, 'pci_slot': None} for l in readings]),
                        ((None, None), readings[:1])):                       # nvidia-smi lists only one of the two
        rows = _twins(monkeypatch, tool, slots)
        assert [(x['memory_used_mb'], x['utilization_pct'], x['temperature_c'], x['clock_mhz']) for x in sorted(rows, key=lambda x: -x['memory_used_mb'])] == [
            (7000, 90.0, None, None), (300, 5.0, None, None)]


def test_a_card_whose_name_is_part_of_another_keeps_its_reading_without_the_address(monkeypatch):
    """'Fake Twin' and 'Fake Twin Ti' are two models: the equal name decides, so neither loses its reading nor takes the other's"""
    dxgi = [TWINS[0], {**TWINS[1], 'name': 'Fake Twin Ti'}]
    rows = _twins(monkeypatch, [_card(0, None, 1.0, 40, 'Fake Twin Ti'), _card(1, None, 1.0, 80)], (None, None), dxgi)
    assert [(x['name'], x['temperature_c']) for x in rows] == [('Fake Twin', 80), ('Fake Twin Ti', 40)]


def test_off_windows_the_inventory_is_collected_once_per_process(monkeypatch):
    """get usage is live: called in a loop (a monitor), it does not redo the whole inventory (plugins, nvidia-smi) on each reading"""
    from hw_ai_probe import inventory
    times_called = []
    monkeypatch.setattr(inventory, 'collect', lambda: times_called.append(1) or {'devices': []})
    usage._process_inventory.cache_clear()
    for _ in range(3): usage.read(system='Linux', readings=lambda: [], cpu=lambda: {})
    usage._process_inventory.cache_clear()
    assert len(times_called) == 1


def test_linux_virtual_machine_time_is_not_counted_twice():
    """guest and guest_nice are already included in user and nice in /proc/stat; summing the 10 columns counted twice"""
    stats = iter(['cpu  100 0 100 800 0 0 0 0 50 0\n', 'cpu  150 0 150 900 0 0 0 0 100 0\n'])
    assert usage.linux_cpu('/does/not/exist', lambda: next(stats))['utilization_pct'] == 50.0


def test_without_counters_get_usage_warns(monkeypatch, capsys):
    """in a sandbox that blocks the counters, the GPU and CPU usage came out null without a warning; now
    get usage warns on stderr, like get devices (the JSON does not change)"""
    monkeypatch.setattr(usage, '_memory', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    warnings = []
    usage.read(counters=lambda: [], dxgi=lambda: [], system='Windows', readings=lambda: [], pcie=lambda: {}, warn=warnings.append)
    assert [a['source'] for a in warnings] == ['pdh'] and warnings[0]['hint']
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(usage, 'read', lambda warn=None, **kw: (warn({'source': 'pdh', 'problem': 'no data', 'hint': 'h'}) if warn else None) or [])
    main.console().run(['get', 'usage', '-o', 'json'])
    o = capsys.readouterr()
    assert 'warning: pdh: no data' in o.err and o.out.strip() == '[]'


def test_off_windows_a_gpu_no_plugin_reads_gets_the_clock_the_kernel_shows():
    """an integrated GPU with no usage plugin came out all null, though the kernel shows its clock now to every user (sysfs of the
    PCI device: the card's act_freq, a GT's act_freq or the DPM level marked '*'). A plugin's clock still wins"""
    from hw_ai_probe.inventory import common
    def gpu(name, slot, backends=()):
        d = common.new_device('gpu', name=name); d['raw'] = {'pci_slot': slot}; d['backends'] = list(backends); return d
    inv = {'devices': [gpu('a', '0000:00:02.0'), gpu('b', '0000:03:00.0'), gpu('c', '0000:04:00.0'),
                       gpu('d', '0000:01:00.0', [{'name': 'fake', 'index': 0}]), gpu('e', '0000:05:00.0'), gpu('f', '0000:06:00.0'),
                       gpu('g', '0000:07:00.0')]}
    common.assign_ids(inv['devices'])
    pci = 'sys/bus/pci/devices/'
    files = {pci + '0000:00:02.0/drm/card17/gt_act_freq_mhz': '300\n',
             pci + '0000:03:00.0/pp_dpm_sclk': '0: 500Mhz\n1: 1800Mhz *\n2: 2400Mhz\n',
             pci + '0000:04:00.0/tile0/gt0/freq0/act_freq': '1250\n',
             pci + '0000:01:00.0/drm/card0/gt_act_freq_mhz': '999\n',
             pci + '0000:06:00.0/power/runtime_status': 'suspended\n', pci + '0000:06:00.0/pp_dpm_sclk': '0: 300Mhz *\n',
             pci + '0000:07:00.0/drm/card2/gt_act_freq_mhz': '0\n'}
    folders = {pci + '0000:00:02.0/drm': ['card17', 'renderD128'], pci + '0000:01:00.0/drm': ['card0'], pci + '0000:07:00.0/drm': ['card2']}
    rows = usage._by_plugins(inv, [{'backend': 'fake', 'index': 0, 'clock_mhz': 135}], read_sys=files.get,
                             list_sys=lambda rel: folders.get(rel, []))
    # f is in runtime suspend: reading its clock could wake it, so it stays unknown; g sleeps (the kernel says 0 MHz)
    assert {r['name']: r['clock_mhz'] for r in rows} == {'a': 300, 'b': 1800, 'c': 1250, 'd': 135, 'e': None, 'f': None, 'g': 0}


def test_the_temperatures_now_are_the_devices_that_have_a_sensor():
    """the temperature of each device that has a sensor, for whoever samples it while a job runs (the AI benchmark, the run
    sentinel): the rows without a reading and the RAM are left out; the inventory is passed on, not collected again (usage.read
    takes it as a function that returns it: given as a dict it broke, and the AI benchmark came out with no temperature at all)"""
    seen = {}
    def read(inventory=None):                                    # as usage.read: the inventory is a function that returns it
        seen['inventory'] = inventory()
        return [{'device': 'memory', 'temperature_c': None}, {'device': 'cpu.0', 'temperature_c': 61.0},
                {'device': 'gpu.0', 'temperature_c': 47}, {'device': 'gpu.1', 'temperature_c': None}]
    assert usage.temperatures(inventory={'devices': []}, read_fn=read) == [{'device': 'cpu.0', 'temperature_c': 61.0},
                                                                            {'device': 'gpu.0', 'temperature_c': 47}]
    assert seen['inventory'] == {'devices': []}
    assert usage.temperatures(read_fn=lambda inventory=None: (_ for _ in ()).throw(OSError('no sensor'))) == []   # a failure: no reading


def test_on_linux_the_temperatures_read_only_the_sensors_and_do_not_wake_a_sleeping_gpu():
    """the temperatures went through the whole usage reading every 2 s (the /proc/stat window, the clocks, the PCIe link) and called the
    card's tool even while that card was in runtime suspend, waking it up and heating the shared cooler during a CPU measure: on Linux
    only the CPU sensor and the cards' plugins are read, and a plugin is read only when one of its cards is awake"""
    cpu = {'id': 'cpu.0', 'type': 'cpu', 'name': 'cpu', 'backends': []}
    gpu = {'id': 'gpu.0', 'type': 'gpu', 'name': 'card', 'backends': [{'name': 'cuda', 'index': 0}], 'raw': {'pci_slot': '0000:01:00.0'}}
    inv = {'devices': [cpu, gpu]}; asked = []
    def readings(only=None):
        asked.append(only('cuda'))
        return [{'backend': 'cuda', 'index': 0, 'temperature_c': 52}] if only('cuda') else []
    def sysfs(status): return lambda rel: status if rel.endswith('power/runtime_status') else None
    awake = usage.temperatures(inventory=inv, system='Linux', cpu_temperature=lambda: 61.0, readings=readings, read_sys=sysfs('active'))
    assert awake == [{'device': 'cpu.0', 'temperature_c': 61.0}, {'device': 'gpu.0', 'temperature_c': 52}]
    asleep = usage.temperatures(inventory=inv, system='Linux', cpu_temperature=lambda: 61.0, readings=readings, read_sys=sysfs('suspended'))
    assert asleep == [{'device': 'cpu.0', 'temperature_c': 61.0}] and asked == [True, False]


def test_the_cpu_temperature_is_the_hottest_cpu_sensor(tmp_path):
    def sensor(n, name, temps):
        d = tmp_path / 'sys' / 'class' / 'hwmon' / f'hwmon{n}'; d.mkdir(parents=True); (d / 'name').write_text(name + '\n')
        for i, t in enumerate(temps, 1): (d / f'temp{i}_input').write_text(f'{t}\n')
    sensor(0, 'acpitz', [99000]); sensor(1, 'coretemp', [48000, 55000, 53000])
    assert usage.linux_cpu_temperature(str(tmp_path)) == 55.0
    assert usage.linux_cpu_temperature(str(tmp_path / 'none')) is None


def test_a_sample_does_not_wake_a_card_that_sleeps(monkeypatch):
    """sampling every second would keep a suspended card awake, and hot, while a job runs on another chip"""
    from hw_ai_probe import gpu_usage, usage
    inv = {'devices': [{'id': 'gpu.0', 'type': 'gpu', 'name': 'A', 'backends': [{'name': 'cuda', 'index': 0}], 'raw': {'pci_slot': '0000:01:00.0'}}]}
    monkeypatch.setattr(usage.platform, 'system', lambda: 'Linux')
    asked = []
    monkeypatch.setattr(gpu_usage, 'read_devices', lambda only=None: asked.append(only('cuda')) or [])
    for status in ('suspended', 'active'):
        rows = usage.sample(inv, read_sys=lambda rel: status if rel.endswith('runtime_status') else None)
        assert [r['device'] for r in rows] == ['memory', 'cpu.0', 'gpu.0']
    usage.sample(inv, device='gpu.0', read_sys=lambda rel: 'suspended' if rel.endswith('runtime_status') else None)
    assert asked == [False, True, True]                     # the chip about to be used is read: its memory before the job is the baseline


def test_outside_windows_the_cpu_name_is_the_one_of_the_inventory():
    """get usage read /proc/cpuinfo on its own, and on ARM its cpu.0 had no name while the inventory's had one"""
    inv = {'devices': [{'type': 'cpu', 'id': 'cpu.0', 'name': 'Neoverse-N2'}]}
    rows = usage.read(system='Linux', inventory=lambda: inv, readings=lambda: [], cpu=lambda: {})
    assert next(r for r in rows if r['device'] == 'cpu.0')['name'] == 'Neoverse-N2'
