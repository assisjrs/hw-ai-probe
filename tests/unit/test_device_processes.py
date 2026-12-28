"""The programs that use each GPU and NPU (device_processes.read and get device-processes). FAKE counters, adapters and processes here."""
import io, json, threading

import pytest

from hw_ai_probe import __main__ as main, contract, device_processes, gpu_usage, usage
from hw_ai_probe.console import Error

MB = 1048576
CARD, INTEGRATED, NPU, SOFTWARE = (f'0x00000000_0x000000{x}' for x in ('a1', 'b2', 'c3', 'd4'))
DXGI = [{'index': 0, 'name': 'Fake iGPU', 'luid': INTEGRATED, 'dedicated_mb': 128, 'shared_mb': 18000, 'software': False},
        {'index': 1, 'name': 'Fake Discrete 8G', 'luid': CARD, 'dedicated_mb': 7956, 'shared_mb': 18000, 'software': False},
        {'index': 2, 'name': 'Basic Render', 'luid': SOFTWARE, 'dedicated_mb': 0, 'shared_mb': 18000, 'software': True}]
NAMES = {10: 'game.exe', 11: 'python.exe', 12: 'browser.exe', 13: 'camera.exe'}


def engine(pid, luid, value, number=0, kind='3d'):
    return {'c': 'utilization percentage', 'i': f'pid_{pid}_luid_{luid}_phys_0_eng_{number}_engtype_{kind}', 'v': value}


def memory(pid, luid, dedicated, shared, phys=0):
    return [{'c': c, 'i': f'pid_{pid}_luid_{luid}_phys_{phys}', 'v': v * MB} for c, v in (('dedicated usage', dedicated), ('shared usage', shared))]


def windows(samples, readings=(), dxgi=DXGI, names=NAMES):
    return device_processes.read(system='Windows', counters=lambda: samples, dxgi=lambda: dxgi, dxcore=lambda: [], readings=lambda: list(readings),
                                 names=lambda: names)


def row(device, pid, utilization, dedicated, shared):
    return {'device': device, 'pid': pid, 'name': NAMES.get(pid), 'utilization_pct': utilization, 'memory_used_mb': dedicated, 'shared_memory_used_mb': shared}


def test_each_program_in_each_chip_it_uses():
    """get usage said that a chip was busy, not who kept it busy. The ids are those of get usage; the software adapter is no chip"""
    rows = windows([engine(12, INTEGRATED, 20.0), engine(12, CARD, 5.0), engine(10, CARD, 60.0), engine(13, NPU, 40.0, kind='neural'), engine(10, SOFTWARE, 9.0),
                    *memory(12, INTEGRATED, 0, 300), *memory(12, CARD, 100, 10), *memory(10, CARD, 2048, 50), *memory(13, NPU, 0, 700)])
    assert rows == [row('gpu.0', 10, 60.0, 2048, 50), row('gpu.0', 12, 5.0, 100, 10), row('gpu.1', 12, 20.0, 0, 300), row('npu.0', 13, 40.0, 0, 700)]
    assert contract.validate(rows, 'get device-processes') == []


def test_the_usage_of_a_program_is_that_of_its_busiest_engine():
    """as in get usage and in the Task Manager: adding up the engines of a chip would tell more than 100%"""
    assert windows([engine(10, CARD, 70.0), engine(10, CARD, 55.0, 1, 'copy'), engine(11, CARD, 10.0)])[0]['utilization_pct'] == 70.0


def test_zero_is_measured_and_null_is_not():
    """a program that has the chip open and idle is at 0; one without a sample of the usage or of the memory is unknown"""
    rows = {r['pid']: r for r in windows([engine(10, INTEGRATED, 0.0), *memory(11, INTEGRATED, 0, 30)])}
    assert rows[10] == row('gpu.1', 10, 0.0, None, None) and rows[11] == row('gpu.1', 11, None, 0, 30)


def test_the_memory_of_linked_cards_adds_up():
    assert windows(memory(10, CARD, 100, 1) + memory(10, CARD, 200, 2, phys=1)) == [row('gpu.0', 10, None, 300, 3)]


def test_a_load_the_counters_do_not_see_leaves_the_programs_of_that_card_unknown():
    """under a CUDA load the counters may show every engine at 0% while the tool of the card says 98%: 0 there would say that nobody uses the
    card. The other chips keep their numbers, and so does the card when the two readings agree"""
    samples = [engine(11, CARD, 0.0), *memory(11, CARD, 5000, 0), engine(12, INTEGRATED, 3.0)]
    def tool(pct): return [{'backend': 'cuda', 'index': 0, 'name': 'Fake Discrete 8G', 'utilization_pct': pct, 'temperature_c': 60, 'clock_mhz': 2000}]
    assert windows(samples, tool(98.0)) == [row('gpu.0', 11, None, 5000, 0), row('gpu.1', 12, 3.0, None, None)]
    assert windows(samples, tool(1.0))[0]['utilization_pct'] == 0.0 and windows(samples, tool(None))[0]['utilization_pct'] == 0.0


def test_an_adapter_nobody_lists_and_a_program_that_ended_are_unknown_not_guessed():
    assert windows([engine(99, INTEGRATED, 1.0)], dxgi=[]) == [row(None, 99, 1.0, None, None)]


def test_a_name_never_shows_the_user(monkeypatch):
    monkeypatch.setenv('USERNAME', 'marianne'); monkeypatch.setenv('USER', 'marianne')
    assert windows([engine(10, CARD, 1.0)], names={10: 'backup-marianne.exe'})[0]['name'] == 'backup-<user>.exe'


def test_no_counter_is_an_error_not_an_empty_list():
    """an empty list says that nobody uses the chips; in a sandbox without the counters nothing was read"""
    with pytest.raises(Error) as e: windows([])
    assert 'counters' in e.value.message and e.value.hint


def test_the_sources_are_read_at_the_same_time():
    """the tool of a card can take longer than the counters: one after the other, a reading took up to 2.2 s on a laptop, and the load of the card
    and that of its programs were of different moments. Here each source only answers when all of them were asked"""
    asked = threading.Barrier(5, timeout=5)
    def source(data): return lambda: (asked.wait(), data)[1]
    rows = device_processes.read(system='Windows', counters=source([engine(10, CARD, 1.0)]), dxgi=source(DXGI), dxcore=source([]), readings=source([]), names=source(NAMES))
    assert rows == [row('gpu.0', 10, 1.0, None, None)]


def test_the_counters_of_the_programs_are_not_those_of_the_chips():
    """both sets have a 'Dedicated Usage': read together, the memory of one program would be told as that of the chip"""
    assert not any('Process Memory' in c for c in usage.COUNTERS) and not any('Adapter Memory' in c for c in device_processes.COUNTERS)


INVENTORY = {'devices': [{'id': 'cpu.0', 'type': 'cpu', 'backends': []},
                         {'id': 'gpu.0', 'type': 'gpu', 'backends': [{'name': 'cuda', 'index': 0}]},
                         {'id': 'gpu.1', 'type': 'gpu', 'backends': [{'name': 'vulkan', 'index': 1}]}]}


def linux(monkeypatch, cards, programs=()):
    warnings = []
    monkeypatch.setattr(gpu_usage, 'read_now', lambda inventory: {'processes': list(programs)})
    return device_processes.read(INVENTORY, system='Linux', readings=lambda: cards, warn=warnings.append), warnings


def test_off_windows_the_plugins_tell_the_programs_and_the_other_chips_are_warned_about(monkeypatch):
    program = {'pid': 11, 'memory_used_mb': 512, 'name': 'python.exe', 'backend': 'cuda', 'index': 0, 'device': 'gpu.0'}
    rows, warnings = linux(monkeypatch, [{'backend': 'cuda', 'index': 0}], [program])
    assert rows == [row('gpu.0', 11, None, 512, None)] and contract.validate(rows, 'get device-processes') == []
    assert len(warnings) == 1 and 'gpu.1' in warnings[0]['problem'] and 'gpu.0' not in warnings[0]['problem'] and warnings[0]['hint']


def test_off_windows_without_a_plugin_that_reads_is_an_error(monkeypatch):
    with pytest.raises(Error) as e: linux(monkeypatch, [])
    assert e.value.hint


def run(*args):
    out = io.StringIO(); code = main.console(collect=lambda: INVENTORY).run(['get', 'device-processes', *args, '-o', 'json'], output=out)
    return code, json.loads(out.getvalue())


def test_the_command_shows_every_chip_or_the_ones_asked_for(monkeypatch):
    rows = [row('gpu.0', 10, 1.0, 2, 3)]; monkeypatch.setattr(device_processes, 'read', lambda **kw: rows)
    assert run() == (0, rows) and run('gpu.0') == (0, rows) and run('gpu.1') == (0, [])            # gpu.1 exists and nobody uses it
    for name in ('gpu.7', 'cpu.0'):
        code, d = run(name); assert code == 2 and name in d['error'] and d['hint']
