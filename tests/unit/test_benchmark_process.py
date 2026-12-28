"""A benchmark in a process of its own: its result, its errors, its warnings and its time limit. The child is a small script here (fake), so no chip
is needed; tests/integration/test_benchmark_process_real.py runs the real command."""
import json, os, signal, sys, tempfile, time, types

import pytest

from hw_ai_probe import benchmark_process as bp, commands, processes, sentinel
from hw_ai_probe.console import Error


@pytest.fixture
def child(monkeypatch):
    """child(script): the script runs in the place of the command; gives the list of the arguments each call would have passed"""
    def use(script):
        calls, start = [], bp._child
        monkeypatch.setattr(bp, 'START', script); monkeypatch.setattr(bp, '_child', lambda argv: calls.append(argv) or start(argv))
        return calls
    return use


@pytest.fixture
def late(monkeypatch):
    """late(line): the time limit is reached when the child writes this, however slow the machine is to start it"""
    ahead = [0]; monkeypatch.setattr(sentinel, 'time', types.SimpleNamespace(**{**vars(time), 'time': lambda: time.time() + ahead[0]}))
    return lambda line: ahead.__setitem__(0, 10000) if line == 'ready' else None


def _gone(pid, wait_s=10):
    ended = lambda: not sentinel.process_alive(pid) or processes.is_zombie(pid); limit = time.time() + wait_s
    while not ended() and time.time() < limit: time.sleep(.05)
    return ended()


def _end(pid):
    """ends a process that the test opened. Windows refuses to end one that is already ending (access denied): what counts is that it goes"""
    try: os.kill(pid, signal.SIGTERM)
    except OSError: pass
    return _gone(pid)


def test_it_gives_the_dict_of_the_command(child):
    calls = child("import json; print(json.dumps({'benchmark': 'ai', 'checked': True, 'name': '\\u00e7'}))")
    assert bp.run('ai', ['gpu.0', 'cpu.0'], {'seconds': 0.5, 'backend': ['cuda', 'openvino'], 'file': None}) == {'benchmark': 'ai', 'checked': True, 'name': 'ç'}
    assert calls == [['run', 'benchmark', 'ai', 'gpu.0', 'cpu.0', '--seconds=0.5', '--backend=cuda,openvino', '-o', 'json']]


def test_the_options_and_the_program_reach_the_command_as_given(child):
    """one device as a text is one device, not its letters; an option in Python style becomes the one of the command; a value that starts with - is a value"""
    calls = child("print('{}')")
    bp.run('custom', 'gpu.0', {'min_similarity_pct': 90, 'answer': '-a.txt'}, command=['python', '-o', 'x'])
    assert calls == [['run', 'benchmark', 'custom', 'gpu.0', '--min-similarity-pct=90', '--answer=-a.txt', '-o', 'json', '--', 'python', '-o', 'x']]


def test_a_program_that_is_not_a_list_is_refused(child):
    child("print('{}')")
    with pytest.raises(Error, match='missing command'): bp.run('custom', command='python x.py')


@pytest.mark.parametrize('timeout_s', [0, -1, None, float('nan'), '60', True])
def test_a_wrong_timeout_is_an_error_before_anything_runs(child, timeout_s):
    calls = child("print('{}')")
    with pytest.raises(Error, match='timeout') as e: bp.run('ai', timeout_s=timeout_s)
    assert e.value.hint and calls == []


def test_an_error_of_the_command_is_the_same_error_here(child):
    child("import json, sys; print(json.dumps({'error': 'unknown device: gpu.9', 'hint': 'list the ids'})); sys.exit(2)")
    with pytest.raises(Error) as e: bp.run('ai', ['gpu.9'])
    assert (e.value.message, e.value.hint) == ('unknown device: gpu.9', 'list the ids')


@pytest.mark.parametrize('script, word', [
    ("import sys; print('RuntimeError: CUDA error: device lost', file=sys.stderr); sys.exit(3)", 'exit code 3'),
    ("import os; os._exit(7)", 'exit code 7'), ("print('not a json')", 'no result'), ("print('[1]')", 'no result')])
def test_a_child_that_fails_without_an_answer_is_an_error_with_a_hint(child, script, word):
    child(script)
    with pytest.raises(Error, match=word) as e: bp.run('ai')
    assert e.value.hint


def test_past_the_limit_the_whole_tree_is_ended(child, late, tmp_path):
    """the program of run benchmark custom has a session of its own: ending only the group of the child would leave it on the chip"""
    pids = tmp_path / 'pids'
    child(f"""import os, subprocess, sys, time
p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True)
open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{p.pid}}'); print('ready', file=sys.stderr, flush=True); time.sleep(120)""")
    log = str(tmp_path / 'runs.jsonl')
    with pytest.raises(Error, match='passed 900 s') as e: bp.run('ai', timeout_s=900, log=log, run='r1', echo=late)
    assert 'timeout_s' in e.value.hint and 'were stopped' in e.value.message
    assert all(_gone(int(p)) for p in pids.read_text().split())
    assert sentinel.health(log)[0]['error_class'] == 'timeout'


@pytest.mark.parametrize('only_the_child_ends', [False, True])
def test_a_process_that_the_system_cannot_end_does_not_hold_the_caller(child, late, monkeypatch, only_the_child_ends):
    """a process stuck inside the driver, often the job that the child opened, ignores the end: the caller gets its error, which does not say
    that everything was stopped"""
    child("""import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], stderr=subprocess.DEVNULL); print('ready', file=sys.stderr, flush=True); time.sleep(120)""")
    left = []
    def end(pid, since):
        left.extend(processes.tree(pid))
        born = {p: sentinel.process_start(p) for p in left}
        if only_the_child_ends: os.kill(pid, signal.SIGTERM); left.remove(pid)
        return born
    monkeypatch.setattr(sentinel, 'END_WAIT_S', .5); monkeypatch.setattr(bp, 'processes', types.SimpleNamespace(**{**vars(processes), 'end_tree': end}))
    try:
        with pytest.raises(Error, match=r'still running \(pid \d+\)') as e: bp.run('ai', timeout_s=900, echo=late)
        assert e.value.hint and int(e.value.message.split('pid ')[1].rstrip(')')) in left
    finally:
        assert all([_end(pid) for pid in left])


def test_a_process_waiting_to_be_collected_has_ended(tmp_path):
    """in a container without an init the children that ended stay in the table: they do not hold the chip"""
    for pid, state in ((1, 'Z'), (2, 'S')): (tmp_path / str(pid)).mkdir(); (tmp_path / str(pid) / 'stat').write_text(f'{pid} (a ) Z) {state} 1 1')
    assert [processes.is_zombie(p, str(tmp_path)) for p in (1, 2, 3)] == [True, False, False]


def test_the_warnings_reach_the_caller(child, capsys):
    """a measure made on battery is lower: whoever called must know it, as whoever reads the terminal does"""
    child("""import sys
print('warning: power: on battery: 30-60% lower (hint: plug it in (AC))', file=sys.stderr)
print('some line of a runtime', file=sys.stderr); print('warning: a runtime said this', file=sys.stderr); print('{}')""")
    warnings, lines = [], []
    bp.run('ai', warn=warnings.append, echo=lines.append)
    assert warnings == [{'source': 'power', 'problem': 'on battery: 30-60% lower', 'hint': 'plug it in (AC)'}]
    assert len(lines) == 3 and capsys.readouterr().err == ''
    bp.run('ai')                                                     # without warn, on stderr like the command
    assert 'warning: power: on battery' in capsys.readouterr().err


@pytest.mark.parametrize('w', [{'source': 'screen', 'problem': 'off: during (part)', 'hint': 'keep it on (hint: do)'}, {'source': 'usage', 'problem': 'x', 'hint': None}])
def test_a_warning_line_reads_back(w): assert commands.read_warning(commands.warning_line(w)) == w


def test_a_warning_with_several_lines_is_not_lost():
    """the text of an exception, which a source of the inventory puts in its warning, may have several lines"""
    line = commands.warning_line({'source': 'openvino', 'problem': 'RuntimeError: a\n  b\n', 'hint': 'c'})
    assert '\n' not in line and commands.read_warning(line) == {'source': 'openvino', 'problem': 'RuntimeError: a | b', 'hint': 'c'}


@pytest.mark.parametrize('end', ["print('ready', file=sys.stderr, flush=True); time.sleep(120)", 'os._exit(7)'])
def test_the_files_of_a_benchmark_that_was_stopped_are_removed(child, late, tmp_path, end):
    """the test file of the disk may have gigabytes, and a process that is killed does not remove it"""
    (tmp_path / 'mine.tmp').write_text('x'); (tmp_path / 'hw-ai-probe-1-other').write_text('x')
    child(f"""import os, sys, tempfile, time; sys.path.insert(0, {bp.ROOT!r})
from hw_ai_probe import benchmarks
folder = tempfile.mkdtemp(prefix=benchmarks.scratch_prefix(), dir='.'); open(os.path.join(folder, 'clip'), 'w').close()
os.close(tempfile.mkstemp(prefix=benchmarks.scratch_prefix(), dir='.')[0]); {end}""")
    with pytest.raises(Error, match='passed 900 s|exit code 7'): bp.run('disk', options={'folder': '.'}, timeout_s=900, cwd=str(tmp_path), echo=late)
    assert sorted(os.listdir(tmp_path)) == ['hw-ai-probe-1-other', 'mine.tmp']


def test_a_folder_that_does_not_exist_is_an_error_with_a_hint(child, tmp_path):
    child("print('{}')")
    with pytest.raises(Error, match='could not run') as e: bp.run('ai', cwd=str(tmp_path / 'nope'))
    assert e.value.hint


def test_the_log_is_the_one_of_the_sentinel(child, tmp_path):
    child("print('{}')"); log = str(tmp_path / 'runs.jsonl')
    bp.run('ai', ['gpu.0'], log=log, run='job-1', device='gpu.0', expected_s=5, sensors=lambda: [{'device': 'gpu.0', 'temperature_c': 60}])
    bp.run('ai', log=log); a, b = sentinel.health(log)
    assert (a['run'], a['task'], a['device'], a['expected_s'], a['status']) == ('job-1', 'benchmark ai', 'gpu.0', 5, 'ok') and a['peak_temperatures']
    assert b['status'] == 'ok' and b['run'] not in ('job-1', None)       # an id of its own: the log is never read as one run


def test_without_a_log_nothing_is_left_behind(child, tmp_path, monkeypatch):
    child("print('{}')"); monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path)); monkeypatch.chdir(tmp_path)
    bp.run('ai'); assert os.listdir(tmp_path) == []


def test_the_child_gets_the_folder_and_the_variables(child, tmp_path, monkeypatch):
    monkeypatch.setenv('KEPT', '1')
    child("import json, os; print(json.dumps([os.getcwd(), os.environ['KEPT'], os.environ['HW_AI_PROBE_PYTHON_CUDA']]).join(['{\"x\": ', '}']))")
    folder, kept, python = bp.run('ai', cwd=str(tmp_path), env={'HW_AI_PROBE_PYTHON_CUDA': 'py'})['x']
    assert os.path.samefile(folder, tmp_path) and (kept, python) == ('1', 'py')


def test_ending_the_caller_ends_the_child(child, tmp_path):
    """Ctrl+C reaches only the caller: the benchmark, in a session of its own, went on using the chip"""
    child("import os, sys, time; print(os.getpid(), file=sys.stderr, flush=True); time.sleep(120)"); log, pids = str(tmp_path / 'l'), []
    def stop(line): pids.append(int(line)); raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt): bp.run('ai', echo=stop, log=log)
    assert _gone(pids[0]) and sentinel.health(log)[0]['error_class'] == 'interrupted'


def test_the_real_command_answers_and_refuses(tmp_path):
    """through the real console, from a folder that has a file with the name of a module: nothing there is imported"""
    (tmp_path / 'json.py').write_text('raise SystemExit(9)')
    r = bp.run('memory', options={'size_mb': 1}, cwd=str(tmp_path), timeout_s=120)
    assert r['benchmark'] == 'memory' and r['checked'] is True
    log = str(tmp_path / 'runs.jsonl')
    for args, message in ((('nope',), 'unknown benchmark: nope'), (('memory', (), {'copies': 2}), '--copies does not apply'), (('memory', (), {'size_mb': 0}), 'invalid --size-mb: 0')):
        with pytest.raises(Error, match=message) as e: bp.run(*args, log=log)
        assert e.value.hint
    assert 'unknown benchmark: nope' in sentinel.health(log)[0]['problem']        # the log alone tells why
