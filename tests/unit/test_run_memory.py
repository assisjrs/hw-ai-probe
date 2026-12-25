"""The memory peak of a watched run: the RAM of its program and the memory it took from its chip, in the log and in the run state."""
import json, sys, threading, time

import pytest

from hw_ai_probe import contract, run_memory, sentinel as s
from hw_ai_probe.__main__ import console

INVENTORY = {'devices': [{'id': 'gpu.0', 'backends': []}]}
FAST = {'memory_every_s': .01, 'usage_every_s': .01}


def rows(used, shared=None, device='gpu.0'): return [{'device': device, 'memory_used_mb': used, 'shared_memory_used_mb': shared}]


def series(*values):
    """a reading that gives these values, one each time, and then repeats the last one; done: set once all were read"""
    left, done = list(values), threading.Event()
    def read(*args, **kw):
        if len(left) == 1: done.set()
        return left.pop(0) if len(left) > 1 else left[0]
    read.done = done
    return read


def watcher(ram=None, usage=None): return run_memory.watcher(INVENTORY, tree_fn=ram or series(None), usage_fn=usage or series([]), **FAST)


def test_a_run_keeps_the_peak_of_ram_and_of_the_chip_not_the_last_reading(tmp_path):
    """who decides what fits together needs the highest moment: at the end the program has already given the memory back"""
    log = str(tmp_path / 'runs.jsonl')
    ram, usage = series((100, 100), (100, 100), (900, 900), (120, 900)), series(rows(500, 50), rows(3000, 250), rows(600, 50))
    with s.Run(log, 'job', device='gpu.0', memory=watcher(ram, usage)):
        assert ram.done.wait(5) and usage.done.wait(5); time.sleep(.05)
    end, [state] = s.events(log)[-1], s.health(log)
    assert (end['process_memory_mb'], end['device_memory_mb']) == (900, 2700)      # 3000 + 250 at the peak, 500 + 50 before the run
    assert (state['process_memory_mb'], state['device_memory_mb']) == (900, 2700)


def test_the_peak_of_an_earlier_job_in_the_same_program_is_not_of_this_run(tmp_path):
    """the system keeps the highest RAM of a process since it was born: a worker that did a big job (5000) and then a small one would show
    the big peak in both. It counts only when it grows during the run"""
    log = str(tmp_path / 'runs.jsonl')
    ram = series((200, 5000), (300, 5000))
    with s.Run(log, 'small', memory=watcher(ram)): assert ram.done.wait(5)
    ram = series((200, 5000), (300, 5000), (300, 6000))
    with s.Run(log, 'big', memory=watcher(ram)): assert ram.done.wait(5)
    assert [r['process_memory_mb'] for r in s.health(log)] == [300, 6000]


def test_a_watched_command_counts_its_own_memory_not_that_of_who_watches(tmp_path):
    """watch_process starts the run in the caller and then follows the child: the RAM of the caller must not stay in the peak"""
    import os
    log = str(tmp_path / 'runs.jsonl'); followed = []
    def ram(pid, since=None):
        followed.append(pid); return (9000, 9000) if pid == os.getpid() else (70, 80)
    s.watch_process(log, 'child', [sys.executable, '-c', 'import time; time.sleep(.3)'], memory=watcher(ram))
    child = next(e['pid'] for e in s.events(log) if e['event'] == 'process')
    assert child in followed and s.health(log)[0]['process_memory_mb'] == 80


def test_a_run_that_fails_or_vanishes_keeps_the_peak_so_far(tmp_path):
    """the run that ran out of memory is the one whose peak matters most; a killed one has only its heartbeats"""
    log = str(tmp_path / 'runs.jsonl'); ram = series((400, 400))
    with pytest.raises(MemoryError):
        with s.Run(log, 'failed', memory=watcher(ram)): ram.done.wait(5); time.sleep(.05); raise MemoryError()
    vanished = s.Run(log, 'vanished', memory=watcher(series((500, 500)))).__enter__()
    time.sleep(.1); vanished.heartbeat('1/2'); vanished.heartbeat('2/2')
    beats = [e.get('process_memory_mb') for e in s.events(log, 'vanished') if e['event'] == 'heartbeat']
    vanished.tail()
    assert beats == [500, None]                                    # a heartbeat repeats no peak that did not change
    assert s.state(s.events(log, 'vanished')[:-1], alive=lambda *a: True)['process_memory_mb'] == 500
    assert s.health(log)[0]['process_memory_mb'] == 400


def test_the_reading_stops_when_the_run_ends(tmp_path):
    """also when the command does not even start: a scheduler that lives for days would gather one reader per run"""
    log = str(tmp_path / 'runs.jsonl'); before = threading.active_count()
    with s.Run(log, 'a', memory=watcher(series((1, 1)))): pass
    s.watch_process(log, 'b', [sys.executable, '-c', 'pass'], memory=watcher(series((1, 1))))
    with pytest.raises(OSError): s.watch_process(log, 'c', [str(tmp_path / 'missing')], memory=watcher(series((1, 1))))
    with pytest.raises(OSError): s.watch_process(log, 'e', [sys.executable, '-c', 'pass'], output_file=str(tmp_path / 'no folder' / 'out'), memory=watcher(series((1, 1))))
    def interrupted(line): raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt): s.watch_process(log, 'd', [sys.executable, '-c', 'print(1)'], echo=interrupted, memory=watcher(series((1, 1))))
    deadline = time.time() + 5
    while threading.active_count() > before and time.time() < deadline: time.sleep(.02)
    assert threading.active_count() == before


def test_a_reading_that_fails_never_stops_the_run(tmp_path):
    log = str(tmp_path / 'runs.jsonl')
    def broken(*args, **kw): raise OSError('no reading')
    with s.Run(log, 'readings', device='gpu.0', memory=watcher(broken, broken)) as r: r.heartbeat('x')
    with s.Run(log, 'watcher', memory=broken) as r: r.heartbeat('x')
    with s.Run(log, 'without'): pass
    for r in s.health(log): assert r['status'] == 'ok' and 'process_memory_mb' not in r and 'device_memory_mb' not in r


def test_the_chip_is_the_one_of_the_run_and_without_it_the_usage_is_not_read(tmp_path):
    """a run without a device has no chip to follow: the usage takes half a second a reading, for nothing"""
    log = str(tmp_path / 'runs.jsonl'); calls = []
    def usage(inventory): calls.append(1); return rows(9000, device='gpu.1') + rows(100)
    with s.Run(log, 'no-device', memory=watcher(usage=usage)): time.sleep(.05)
    assert calls == []
    with s.Run(log, 'gpu', device='gpu.0', memory=watcher(usage=usage)): time.sleep(.05)
    assert s.health(log)[1]['device_memory_mb'] == 0


def test_the_first_chip_reading_is_not_the_time_of_the_run(tmp_path):
    """the memory in use before the run is read before its clock starts, as the temperatures are"""
    log = str(tmp_path / 'runs.jsonl'); t = [1000.0]
    def usage(inventory):
        if len(s.events(log)) == 0: t[0] += 3
        return rows(1)
    with s.Run(log, 'x', device='gpu.0', memory=watcher(usage=usage), clock=lambda: t[0]): pass
    assert s.events(log)[-1]['elapsed_s'] == 0


def test_a_memory_written_by_other_code_does_not_break_the_state(tmp_path):
    log = tmp_path / 'runs.jsonl'
    events = [{'event_at': '2026-12-13T10:00:00Z', 'run': 'x', 'event': 'start'},
              {'event_at': '2026-12-13T10:00:01Z', 'run': 'x', 'event': 'heartbeat', 'process_memory_mb': 70},
              *({'event_at': '2026-12-13T10:00:02Z', 'run': 'x', 'event': 'heartbeat', 'process_memory_mb': bad} for bad in ('1', True, None, float('nan'), -5, 2.5)),
              {'event_at': '2026-12-13T10:00:09Z', 'run': 'x', 'event': 'end', 'status': 'ok'}]
    log.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    [state] = s.health(str(log))
    assert state['process_memory_mb'] == 70 and contract.validate([state], 'get runs') == []


def test_the_console_shows_the_peaks_within_the_contract(tmp_path, capsys):
    log = str(tmp_path / 'runs.jsonl'); usage = series(rows(10), rows(50))
    try:
        with s.Run(log, 'job', device='gpu.0', memory=watcher(series((300, 300)), usage)): usage.done.wait(5); time.sleep(.05); raise MemoryError()
    except MemoryError: pass
    for args, command in ((['get', 'runs'], 'get runs'), (['get', 'health'], 'get health'), (['logs', 'run', 'job'], 'logs run')):
        assert console(collect=lambda: {}).run(args + ['--log', log, '-o', 'json']) == 0
        data = json.loads(capsys.readouterr().out)
        assert contract.validate(data, command) == [], command
        row = data['problems'][0] if command == 'get health' else data[-1]
        assert (row['process_memory_mb'], row['device_memory_mb']) == (300, 40), command
