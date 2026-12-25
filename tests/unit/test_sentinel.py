"""Sentinel: sensors of the time spent in a run that say whether it got stuck, the errors it had and logs an AI can audit
(health check). An isolated module of the library: each run becomes
events in a JSONL log in English (start, heartbeat, end, error), in the file the caller points to; health comes from reading the log."""
import json, subprocess, sys, time

import pytest

from hw_ai_probe import sentinel as s


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


@pytest.fixture
def clock(): return Clock()


def _events(path): return [json.loads(l) for l in open(path, encoding='utf-8')]


def test_a_run_that_ends_well_leaves_start_heartbeat_and_end(tmp_path, clock):
    log = tmp_path / 'runs.jsonl'
    with s.Run(str(log), 'job-1', task='task-a', device='gpu.0', expected_s=60, clock=clock) as ex:
        clock.t += 10; ex.heartbeat('frame 10/49')
        clock.t += 20
    ev = _events(log)
    assert [e['event'] for e in ev] == ['start', 'heartbeat', 'end']
    assert ev[0] == {'event_at': ev[0]['event_at'], 'run': 'job-1', 'event': 'start', 'task': 'task-a', 'device': 'gpu.0', 'expected_s': 60, 'pid': ev[0]['pid'],
                     'pid_started_at': ev[0]['pid_started_at']}
    assert ev[1]['message'] == 'frame 10/49' and ev[1]['elapsed_s'] == 10
    assert ev[2]['status'] == 'ok' and ev[2]['elapsed_s'] == 30


def test_classified_error_is_re_raised(tmp_path, clock):
    log = tmp_path / 'runs.jsonl'
    with pytest.raises(RuntimeError):
        with s.Run(str(log), 'x', clock=clock):
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
    end = _events(log)[-1]
    assert end['event'] == 'error' and end['error_class'] == 'out_of_memory' and 'CUDA out of memory' in end['message']


@pytest.mark.parametrize('text, klass', [
    ('MemoryError', 'out_of_memory'), ('RuntimeError: CUDA error: out of memory', 'out_of_memory'),
    ('std::bad_alloc', 'out_of_memory'), ('FileNotFoundError: [Errno 2] No such file', 'missing_file'),
    ('device lost (nvlddmkm)', 'device_lost'), ('CUDA error: an illegal memory access', 'device_error'),
    ('TimeoutError: passed 240 s', 'timeout'), ('checks passed 10/12', 'unknown'), ('KeyboardInterrupt', 'interrupted'), ('ValueError: bad', 'unknown')])
def test_error_classes(text, klass):
    assert s.classify(text) == klass


def test_health_reads_the_log_and_gives_the_state_of_each_run(tmp_path, clock):
    log = str(tmp_path / 'runs.jsonl')
    with s.Run(log, 'ok-1', expected_s=10, clock=clock): clock.t += 5
    try:
        with s.Run(log, 'error-1', clock=clock): raise MemoryError()
    except MemoryError: pass
    alive_run = s.Run(log, 'alive-1', expected_s=100, heartbeat_max_s=30, clock=clock); alive_run.__enter__()
    stopped_run = s.Run(log, 'stopped-1', expected_s=1000, heartbeat_max_s=30, clock=clock); stopped_run.__enter__()
    slow_run = s.Run(log, 'slow-1', expected_s=10, heartbeat_max_s=600, clock=clock); slow_run.__enter__()
    clock.t += 40; alive_run.heartbeat()
    health = {r['run']: r for r in s.health(log, now=clock())}
    assert health['ok-1']['status'] == 'ok' and health['ok-1']['elapsed_s'] == 5
    assert health['error-1']['status'] == 'error' and health['error-1']['error_class'] == 'out_of_memory'
    assert health['alive-1']['status'] == 'running'
    assert health['stopped-1']['status'] == 'stalled' and 'no heartbeat' in health['stopped-1']['problem']
    assert health['slow-1']['status'] == 'stalled' and 'expected' in health['slow-1']['problem']   # 40 s with 10 expected


def test_health_of_a_missing_log_is_empty(tmp_path):
    assert s.health(str(tmp_path / 'missing.jsonl')) == []


def test_broken_line_in_the_log_does_not_break_the_reading(tmp_path, clock):
    log = tmp_path / 'runs.jsonl'
    with s.Run(str(log), 'a', clock=clock): pass
    with open(log, 'a', encoding='utf-8') as f: f.write('{broken\n')
    assert [r['run'] for r in s.health(str(log), now=clock())] == ['a']


def test_events_of_a_run(tmp_path, clock):
    log = str(tmp_path / 'runs.jsonl')
    with s.Run(log, 'a', clock=clock): pass
    with s.Run(log, 'b', clock=clock): pass
    assert [e['run'] for e in s.events(log, 'b')] == ['b', 'b']


def test_watch_process_marks_the_heartbeat_by_output_and_the_exit_code(tmp_path):
    """an outside command: each output line is a sign of life; a nonzero code becomes an error classified from the output"""
    log = str(tmp_path / 'runs.jsonl')
    code = s.watch_process(log, 'proc-ok', [sys.executable, '-c', 'print("one"); print("two")'], expected_s=30)
    assert code == 0 and [e['event'] for e in s.events(log, 'proc-ok')] == ['start', 'process', 'heartbeat', 'heartbeat', 'end']   # the child's pid
    code = s.watch_process(log, 'proc-error', [sys.executable, '-c', 'import sys; print("CUDA out of memory"); sys.exit(3)'])
    end = s.events(log, 'proc-error')[-1]
    assert code == 3 and end['event'] == 'error' and end['error_class'] == 'out_of_memory' and end['exit_code'] == 3


def test_watch_process_ends_by_pid_what_exceeds_the_limit(tmp_path):
    log = str(tmp_path / 'runs.jsonl')
    code = s.watch_process(log, 'stuck', [sys.executable, '-c', 'import time; time.sleep(30)'], timeout_s=1)
    end = s.events(log, 'stuck')[-1]
    assert code == s.TIMEOUT_EXIT_CODE and end['error_class'] == 'timeout'


def test_with_no_state_nothing_is_written_outside_the_log(tmp_path, clock):
    with s.Run(str(tmp_path / 'runs.jsonl'), 'a', clock=clock): pass
    assert sorted(p.name for p in tmp_path.iterdir()) == ['runs.jsonl']


def test_watch_process_forwards_the_output_when_asked(tmp_path):
    """in a watched command, the program output keeps showing up for the caller"""
    seen_list = []
    s.watch_process(str(tmp_path / 'runs.jsonl'), 'echo', [sys.executable, '-c', 'print("hi"); print("bye")'], echo=seen_list.append)
    assert seen_list == ['hi', 'bye']


def test_watch_process_with_an_output_file_separates_the_result_from_the_log(tmp_path):
    """a program that writes the RESULT to stdout (llama-bench -o json) and the log to stderr: the result goes whole
    to the file; the log is what serves as the sign of life (and as the echo); the error is classified from the log"""
    log, output, echo = str(tmp_path / 'runs.jsonl'), tmp_path / 'result.json', []
    prog = 'import sys, json; print("loading", file=sys.stderr); print(json.dumps({"ok": 1})); print("ready", file=sys.stderr)'
    code = s.watch_process(log, 'with-file', [sys.executable, '-c', prog], output_file=str(output), echo=echo.append)
    assert code == 0 and json.loads(output.read_text(encoding='utf-8')) == {'ok': 1} and echo == ['loading', 'ready']
    prog = 'import sys; print("{}"); print("CUDA out of memory", file=sys.stderr); sys.exit(2)'
    assert s.watch_process(log, 'with-file-error', [sys.executable, '-c', prog], output_file=str(output)) == 2
    assert s.events(log, 'with-file-error')[-1]['error_class'] == 'out_of_memory'


# ---------------- a run whose process died from outside does not stay 'running' forever ----------------
def test_start_records_the_pid_and_so_does_the_watched_process(tmp_path):
    import os
    log = str(tmp_path / 'runs.jsonl')
    with s.Run(log, 'here'): pass
    assert _events(log)[0]['pid'] == os.getpid()
    s.watch_process(log, 'child', [sys.executable, '-c', 'print(1)'])
    ev = [e for e in _events(log) if e['run'] == 'child']
    assert any(e['event'] == 'process' and e['pid'] != os.getpid() for e in ev)


def test_process_that_vanished_without_an_end_becomes_lost(tmp_path, clock):
    log = str(tmp_path / 'runs.jsonl')
    s._write(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'vanished', 'event': 'start', 'pid': 111})
    s._write(log, {'event_at': '2026-12-11T10:00:01+00:00', 'run': 'vanished', 'event': 'process', 'pid': 222})
    s._write(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'alive', 'event': 'start', 'pid': 333})
    s._write(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'old', 'event': 'start'})                 # old log, without pid
    r = {x['run']: x for x in s.health(log, now=s._t('2026-12-11T10:05:00+00:00'), alive=lambda pid, start=None: pid == 333)}
    assert r['vanished']['status'] == 'lost' and '222' in r['vanished']['problem']
    assert r['alive']['status'] == 'running' and r['old']['status'] == 'running'
def test_a_child_gone_while_its_watcher_lives_is_not_lost(tmp_path):
    """the child exited but a grandchild still holds its output open: the watcher (the start pid) is alive and will write the end.
    The run is only lost when neither the watcher nor the child is alive; state() answers for one run from its own events"""
    log = str(tmp_path / 'runs.jsonl')
    s._write(log, {'event_at': '2026-12-11T10:00:00+00:00', 'run': 'held', 'event': 'start', 'pid': 111})
    s._write(log, {'event_at': '2026-12-11T10:00:01+00:00', 'run': 'held', 'event': 'process', 'pid': 222})
    now = s._t('2026-12-11T10:05:00+00:00')
    assert s.state(s.events(log, 'held'), now=now, alive=lambda pid, start=None: pid == 111)['status'] == 'running'
    assert s.state(s.events(log, 'held'), now=now, alive=lambda pid, start=None: False)['status'] == 'lost'




# ---------------- temperatures of the run (sensors given by the caller) ----------------
def test_a_run_records_the_temperatures_and_health_shows_the_peak_of_each_device(tmp_path, clock):
    """the log only said whether a run was alive: a job that cooked the GPU looked like any other. With sensors (a function the caller
    gives: the sentinel stays apart from the rest of the library), the start, the end and the heartbeats spaced by sensors_every_s
    carry the temperatures, and the run state keeps the hottest reading of each device"""
    log = str(tmp_path / 'runs.jsonl'); readings = iter([55.0, 71.0, 90.0, 66.0])
    def sensors(): t = next(readings); return [{'device': 'cpu.0', 'temperature_c': t}, {'device': 'gpu.0', 'temperature_c': t - 10}]
    with s.Run(log, 'hot', sensors=sensors, sensors_every_s=30, clock=clock) as ex:
        clock.t += 31; ex.heartbeat('step 1')                        # 31 s after the start reading: reads (71)
        clock.t += 5; ex.heartbeat('step 2')                         # 5 s later: no new reading
        clock.t += 40; ex.heartbeat('step 3')                        # reads (90)
    ev = s.events(log, 'hot')
    assert [('temperatures' in e) for e in ev] == [True, True, False, True, True]
    assert ev[-1]['temperatures'] == [{'device': 'cpu.0', 'temperature_c': 66.0}, {'device': 'gpu.0', 'temperature_c': 56.0}]
    state = s.health(log)[0]
    assert state['status'] == 'ok' and state['peak_temperatures'] == [{'device': 'cpu.0', 'temperature_c': 90.0},
                                                                      {'device': 'gpu.0', 'temperature_c': 80.0}]


def test_without_sensors_or_with_a_broken_one_the_run_goes_on_without_temperatures(tmp_path, clock):
    log = str(tmp_path / 'runs.jsonl')
    with s.Run(log, 'plain', clock=clock) as ex: ex.heartbeat('x')
    def broken(): raise OSError('sensor gone')
    with s.Run(log, 'broken', sensors=broken, clock=clock) as ex: ex.heartbeat('x')
    assert not any('temperatures' in e for e in s.events(log))
    assert all('peak_temperatures' not in r for r in s.health(log)) and [r['status'] for r in s.health(log)] == ['ok', 'ok']


def test_reading_the_sensors_is_not_counted_as_the_run_time(tmp_path, clock):
    """reading the temperatures takes seconds on Windows (3.6 s on a 2013 laptop): a run of 0.9 s came out with elapsed_s 5.7 and its
    first heartbeat at 3.9 s. The run time starts after the start reading and each event takes its time before reading the sensors"""
    log = str(tmp_path / 'runs.jsonl')
    def slow_sensors(): clock.t += 3; return [{'device': 'cpu.0', 'temperature_c': 60.0}]
    with s.Run(log, 'slow-sensors', sensors=slow_sensors, sensors_every_s=0, clock=clock) as ex:
        clock.t += 1; ex.heartbeat('x')
    events = s.events(log)
    assert [e.get('elapsed_s') for e in events] == [None, 1.0, 4.0]       # 1 s of work, then the heartbeat reading (3 s, inside the run)
    assert all(e.get('temperatures') for e in events)


def test_the_problem_of_a_command_that_exits_nonzero_says_the_exit_code(tmp_path):
    """a command that printed 'working' and exited with 3 showed only 'working' as its problem, and one that printed nothing showed
    no problem at all: the exit code comes first, then the last output"""
    log = str(tmp_path / 'runs.jsonl')
    s.watch_process(log, 'talks', [sys.executable, '-c', 'import sys; print("working"); sys.exit(3)'])
    s.watch_process(log, 'silent', [sys.executable, '-c', 'import sys; sys.exit(4)'])
    problems = {r['run']: r['problem'] for r in s.health(log)}
    assert problems == {'talks': 'exit code 3: working', 'silent': 'exit code 4'}


def test_watch_process_passes_the_sensors_on(tmp_path):
    log = str(tmp_path / 'runs.jsonl')
    code = s.watch_process(log, 'proc', [sys.executable, '-c', 'print("one")'], sensors=lambda: [{'device': 'cpu.0', 'temperature_c': 60.0}])
    assert code == 0 and s.health(log)[0]['peak_temperatures'] == [{'device': 'cpu.0', 'temperature_c': 60.0}]


def test_the_temperatures_of_runs_follow_the_contract(tmp_path, capsys):
    from hw_ai_probe import contract
    from hw_ai_probe import __main__ as main
    log = str(tmp_path / 'runs.jsonl')
    with s.Run(log, 'hot', sensors=lambda: [{'device': 'gpu.0', 'temperature_c': 88.0}]) as ex: ex.heartbeat('x')
    try:
        with s.Run(log, 'failed', sensors=lambda: [{'device': 'gpu.0', 'temperature_c': 95.0}]): raise RuntimeError('CUDA error: device lost')
    except RuntimeError: pass
    for args, command in ((['get', 'runs'], 'get runs'), (['get', 'health'], 'get health'), (['logs', 'run', 'hot'], 'logs run')):
        assert main.console().run(args + ['--log', log, '-o', 'json']) == 0
        assert contract.validate(json.loads(capsys.readouterr().out), command) == [], command


def test_health_does_not_break_on_temperatures_written_by_other_code(tmp_path):
    """the log may be written by another program: a temperatures field that is not a list, an entry without a device or a value that
    is not a finite number are skipped, and health still answers within the contract"""
    from hw_ai_probe import contract
    log = tmp_path / 'runs.jsonl'
    rows = [{'event_at': '2026-12-13T10:00:00Z', 'run': 'x', 'event': 'start', 'temperatures': 7},
            {'event_at': '2026-12-13T10:00:05Z', 'run': 'x', 'event': 'heartbeat', 'temperatures': [{'temperature_c': 80}, 'hot',
             {'device': 'gpu.0', 'temperature_c': float('nan')}, {'device': 'gpu.0', 'temperature_c': 70}]},
            {'event_at': '2026-12-13T10:00:09Z', 'run': 'x', 'event': 'end', 'status': 'ok'}]
    log.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    state = s.health(str(log))[0]
    assert state['peak_temperatures'] == [{'device': 'gpu.0', 'temperature_c': 70}]
    assert contract.validate([state], 'get runs') == []


def test_on_macos_the_process_start_comes_from_ps():
    """macOS has no /proc: ps says when the process started (lstart). The defect: the start and process events came out without
    pid_started_at there, so a reused pid could be taken for the run's process"""
    import datetime
    utc = datetime.timezone.utc
    assert s.process_start(77, system='darwin', ps=lambda pid: 'Tue Dec 15 02:31:23 2026\n') == datetime.datetime(2026, 12, 15, 2, 31, 23, tzinfo=utc).timestamp()
    assert s.process_start(77, system='darwin', ps=lambda pid: 'Mon Dec  7 09:05:01 2026\n') == datetime.datetime(2026, 12, 7, 9, 5, 1, tzinfo=utc).timestamp()
    for unknown in (None, '', 'ps: no such process', 'Seg Dez 15 02:31:23 2026'):
        assert s.process_start(77, system='darwin', ps=lambda pid: unknown) is None


def test_on_macos_ps_is_asked_in_utc_and_in_the_c_locale(monkeypatch):
    """lstart is written in the time zone and language of the environment: asked in UTC and in the C locale it reads the same on
    every machine. The defect it catches: a start time off by the time zone, or unreadable in another language"""
    calls = []
    def run(cmd, **kw):
        calls.append((cmd, kw)); return subprocess.CompletedProcess(cmd, 0, 'Tue Dec 15 02:31:23 2026\n', '')
    monkeypatch.setattr(s.subprocess, 'run', run)
    assert s._lstart(77) == 'Tue Dec 15 02:31:23 2026\n'
    cmd, kw = calls[0]
    assert cmd == ['ps', '-p', '77', '-o', 'lstart='] and kw['env']['TZ'] == 'UTC' and kw['env']['LC_ALL'] == 'C' and kw['timeout']


def test_a_child_of_an_ended_command_that_holds_the_output_does_not_escape_the_limit(tmp_path):
    """the command ended and its child kept the output open: the limit was not looked at and the watcher waited for that child"""
    log = str(tmp_path / 'l'); t0 = time.time()
    command = "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']).pid)"; pids = []
    code = s.watch_process(log, 'r', [sys.executable, '-c', command], timeout_s=3, echo=pids.append)
    assert code == s.TIMEOUT_EXIT_CODE and time.time() - t0 < 40
    if sys.platform != 'win32':                                      # there, processes.end_tree reaches it (hw_ai_probe.benchmark_process)
        while s.process_alive(int(pids[0])) and time.time() - t0 < 40: time.sleep(.05)        # the system collects it when it can
        assert not s.process_alive(int(pids[0]))


@pytest.mark.parametrize('same', [True, False])
def test_a_pid_that_now_belongs_to_another_process_is_not_ended(tmp_path, monkeypatch, same):
    """the command ended, was collected and its pid went to a program of someone else, before the limit was reached"""
    births = iter([1000.0, 1000.0]); monkeypatch.setattr(s, 'process_start', lambda pid: next(births, 1000.0 if same else 2000.0)); ended = []
    command = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(4)'])"
    s.watch_process(str(tmp_path / 'l'), 'r', [sys.executable, '-c', command], timeout_s=2, end_tree=lambda pid, since: ended.append(pid))
    assert bool(ended) is same


def test_a_failure_right_after_the_start_ends_the_command(tmp_path, monkeypatch):
    pids = []
    def fail(self, pid): pids.append(pid); raise OSError('disk full')
    monkeypatch.setattr(s.Run, 'process', fail); log = str(tmp_path / 'l')
    with pytest.raises(OSError, match='disk full'): s.watch_process(log, 'r', [sys.executable, '-c', 'import time; time.sleep(60)'])
    assert not s.process_alive(pids[0]) and s.health(log)[0]['status'] == 'error'


def test_a_command_that_does_not_start_is_an_error_in_the_log(tmp_path):
    log = str(tmp_path / 'l')
    with pytest.raises(OSError): s.watch_process(log, 'r', [str(tmp_path / 'nothing')])
    assert s.health(log)[0]['status'] == 'error'


def test_an_exception_in_the_watcher_ends_the_command(tmp_path):
    """Ctrl+C reaches only the watcher: the command, in a session of its own, went on with no one watching it"""
    log, pids = str(tmp_path / 'l'), []
    def stop(line): pids.append(int(line)); raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        s.watch_process(log, 'r', [sys.executable, '-c', 'import os, time; print(os.getpid(), flush=True); time.sleep(60)'], echo=stop)
    assert not s.process_alive(pids[0]) and s.health(log)[0]['error_class'] == 'interrupted'
