"""Health through the console: get runs, get health and logs run, always over the log the caller points to (--log)."""
import json

import pytest

from hw_ai_probe import sentinel as s
from hw_ai_probe.__main__ import console


def _json(capsys, *argv, code=0):
    exit_code = console(collect=lambda: {}).run(list(argv) + ['-o', 'json']); out = capsys.readouterr().out
    assert exit_code == code, out
    return json.loads(out)


@pytest.fixture
def log(tmp_path):
    path = str(tmp_path / 'runs.jsonl')
    with s.Run(path, 'ok-1', task='voice', device='gpu.0', expected_s=10): pass
    try:
        with s.Run(path, 'error-1', task='task-a'): raise MemoryError()
    except MemoryError: pass
    return path


def test_get_runs_and_health(log, capsys):
    runs = _json(capsys, 'get', 'runs', '--log', log)
    assert [(r['run'], r['status']) for r in runs] == [('ok-1', 'ok'), ('error-1', 'error')]
    h = _json(capsys, 'get', 'health', '--log', log)
    assert h['run_count'] == 2 and h['ok_count'] == 1 and h['error_count'] == 1 and h['stalled_count'] == 0 and h['healthy'] is False
    assert [p['run'] for p in h['problems']] == ['error-1'] and h['problems'][0]['error_class'] == 'out_of_memory'


def test_logs_run(log, capsys):
    assert [e['event'] for e in _json(capsys, 'logs', 'run', 'error-1', '--log', log)] == ['start', 'error']
    assert _json(capsys, 'logs', 'run', 'nothing', '--log', log, code=2)['hint'].startswith('list the runs')


def test_logs_run_takes_one_run_and_refuses_more(log, capsys):
    """logs run ok-1 error-1 showed the events of ok-1 only and dropped error-1 without a word (exit 0). Now a second run is an
    error that says how to see several runs"""
    e = _json(capsys, 'logs', 'run', 'ok-1', 'error-1', '--log', log, code=2)
    assert e['error'] == 'logs run takes one run, got 2: ok-1 error-1' and 'get runs ok-1 error-1 --log' in e['hint']


def test_without_a_log_it_says_what_to_do(capsys):
    assert '--log' in _json(capsys, 'get', 'health', code=2)['hint']


def test_the_user_folder_comes_out_as_a_tilde(capsys, tmp_path, monkeypatch):
    """a log inside the user folder: the folder must not appear in the output. The user folder is pointed at tmp_path, so the
    test is the same on Windows (USERPROFILE) and on Linux (HOME, where tmp_path is under /tmp)"""
    import os
    monkeypatch.setenv('HOME', str(tmp_path)); monkeypatch.setenv('USERPROFILE', str(tmp_path))
    home_dir = os.path.expanduser('~'); path = str(tmp_path / 'runs.jsonl')
    assert path.lower().startswith(home_dir.lower())
    with s.Run(path, 'a'): pass
    output = json.dumps(_json(capsys, 'get', 'health', '--log', path)) + json.dumps(_json(capsys, 'get', 'runs', '--log', path))
    assert home_dir.lower() not in output.lower() and home_dir.replace('\\', '\\\\').lower() not in output.lower()


def test_logs_run_follow_also_removes_the_user_folder(capsys, tmp_path):
    """--follow used to print the raw events, with the user folder"""
    import os
    home_dir = os.path.expanduser('~'); path = str(tmp_path / 'runs.jsonl')
    try:
        with s.Run(path, 'b'): raise FileNotFoundError(os.path.join(home_dir, 'secret', 'x.bin'))
    except FileNotFoundError: pass
    exit_code = console(collect=lambda: {}).run(['logs', 'run', 'b', '--log', path, '--follow']); out = capsys.readouterr().out
    assert exit_code == 0 and 'secret' in out and home_dir.lower() not in out.lower() and home_dir.replace('\\', '\\\\').lower() not in out.lower()


def test_get_runs_with_a_name_not_in_the_log_is_an_error(log, capsys):
    """get runs <typo> answered '(nothing)' with exit 0, as if the run had not started yet; logs run <typo> already said 'unknown run'.
    A name that is not in the log is an error that says how to list them; the names that are there still filter"""
    assert [r['run'] for r in _json(capsys, 'get', 'runs', 'ok-1', '--log', log)] == ['ok-1']
    e = _json(capsys, 'get', 'runs', 'ok-1', 'typo', '--log', log, code=2)
    assert e['error'] == 'unknown run: typo' and 'get runs --log' in e['hint']


def test_logs_run_follow_ends_when_the_run_is_lost(capsys, tmp_path, monkeypatch):
    """a run whose process died without an end event never writes one: --follow waited forever. Once the run is lost (as get runs
    says), it prints what there is and ends with an error that names the process"""
    import time
    path = str(tmp_path / 'runs.jsonl')
    r = s.Run(path, 'gone', clock=lambda: time.time() - 600); r.__enter__(); r.heartbeat('only one')
    s._write(path, {'run': 'other', 'event': 'start'})        # another run's broken event: following 'gone' reads only its own
    monkeypatch.setattr(s, 'process_alive', lambda pid, start=None: False)
    monkeypatch.setattr(time, 'sleep', lambda seconds: pytest.fail('--follow kept waiting for a lost run'))
    exit_code = console(collect=lambda: {}).run(['logs', 'run', 'gone', '--log', path, '--follow', '-o', 'json'])
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(x).get('event') for x in lines[:-1]] == ['start', 'heartbeat']
    e = json.loads(lines[-1])
    assert exit_code == 2 and e['error'].startswith('run lost: process') and 'get runs' in e['hint']


def test_explain_runs_describes_each_field_of_the_runs():
    """explain merges the fields of get runs and logs run: a field the run list defines keeps its meaning (status: ok, error,
    running, stalled or lost), and no description points back to explain itself"""
    f = console(collect=lambda: {}).explain('runs')['fields']
    assert f['status'].startswith('ok, error, running, stalled or lost')
    assert 'out_of_memory' in f['error_class'] and 'explain' not in f['error_class']


def test_explain_runs_says_when_a_run_is_stalled_or_lost():
    """status listed its values with no rule: a reader could not tell stalled from running without the README. It names the two
    limits of stalled (heartbeat_max_s, and the factor of expected_s the sentinel uses) and what lost means"""
    status = console(collect=lambda: {}).explain('runs')['fields']['status']
    assert 'heartbeat_max_s' in status and f'{s.SLOW_FACTOR:g} times expected_s' in status
    assert 'lost' in status and 'without an end event' in status


@pytest.mark.parametrize('argv', [('get', 'runs'), ('get', 'health'), ('logs', 'run', 'job-1')])
def test_a_log_that_does_not_exist_is_an_error(tmp_path, capsys, argv):
    """a wrong --log path answered 'healthy: True' with zero runs: it looked fine. It is an error that says what to check"""
    missing = str(tmp_path / 'nothing.jsonl')
    e = _json(capsys, *argv, '--log', missing, code=2)
    assert e['error'].startswith('log not found') and '--log' in e['hint']


def test_logs_run_follow_outputs_ascii_json(tmp_path, capsys):
    """the rest of the console writes ASCII JSON (readable on any Windows code page): --follow must match"""
    path = str(tmp_path / 'runs.jsonl')
    with s.Run(path, 'accents') as r: r.heartbeat('ação concluída')
    exit_code = console(collect=lambda: {}).run(['logs', 'run', 'accents', '--log', path, '--follow'])
    out = capsys.readouterr().out
    assert exit_code == 0 and out.isascii()
    events = [json.loads(line) for line in out.splitlines()]
    assert events[1]['message'] == 'ação concluída'


def test_the_id_given_by_the_caller_links_every_event_and_finds_the_run(tmp_path, capsys):
    """a program links its own records to the log by the id it chose: an event without it (the error one, above all) or a query that
    does not find it would lose the run"""
    import sys, uuid
    path = str(tmp_path / 'runs.jsonl'); inside, command, other = (str(uuid.uuid4()) for _ in range(3))
    with pytest.raises(ValueError):
        with s.Run(path, inside) as r: r.heartbeat('1/2'); raise ValueError('bad')
    s.watch_process(path, command, [sys.executable, '-c', 'import sys; print("working"); sys.exit(3)'])
    with s.Run(path, other): pass
    assert [e['event'] for e in s.events(path, inside)] == ['start', 'heartbeat', 'error']
    assert [e['event'] for e in s.events(path, command)] == ['start', 'process', 'heartbeat', 'error']
    assert len(s.events(path)) == 9 and all(e['run'] in (inside, command, other) for e in s.events(path))
    for run in (inside, command):
        state = s.state(s.events(path, run))
        assert (state['run'], state['status']) == (run, 'error') and _json(capsys, 'get', 'runs', run, '--log', path) == [state]


def test_two_uses_of_the_same_id_in_a_log_are_one_run(tmp_path):
    """the documented reason for an id of its own per run: the second use continues the first, and its end is the end of both"""
    path = str(tmp_path / 'runs.jsonl')
    with pytest.raises(ValueError):
        with s.Run(path, 'same', task='first'): raise ValueError('bad')
    with s.Run(path, 'same', task='second'): pass
    assert [(r['run'], r['task'], r['status']) for r in s.health(path)] == [('same', 'first', 'ok')]
