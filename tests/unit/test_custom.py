"""The benchmark of a program given by the caller (custom.py): the program, its input and the expected answer come from outside. The
programs here are small real Python scripts; the devices and the usage readings are fake."""
import json, os, subprocess, sys, time

import pytest

from hw_ai_probe import contract, custom, run_memory, sentinel
from hw_ai_probe.console import Error
from hw_ai_probe.inventory.common import new_device

INV = {'devices': [new_device('gpu', id='gpu.0', name='Fake Big', memory_mb=8192, backends=[{'name': 'cuda', 'index': 0}]),
                   new_device('gpu', id='gpu.1', name='Fake Small', shared_memory=True, backends=[{'name': 'openvino', 'device': 'GPU.0'}, {'name': 'vulkan', 'index': 1}]),
                   new_device('cpu', id='cpu.0', name='Fake CPU', backends=[{'name': 'openvino', 'device': 'CPU'}])]}


def usage_row(device, **values):
    return {'device': device, 'name': None, 'utilization_pct': None, 'memory_used_mb': None, 'shared_memory_used_mb': None, 'memory_mb': None,
            'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None, **values}


@pytest.fixture
def run(tmp_path):
    """run(code of the program, expected answer, …) → the result, already checked against the contract"""
    def go(code, expected='ok', args=(), **options):
        program = tmp_path / 'program.py'; program.write_text(code, encoding='utf-8')
        target = tmp_path / 'expected.txt'; target.write_bytes(expected if isinstance(expected, bytes) else expected.encode())
        options.setdefault('usage_fn', lambda inv: [])
        r = custom.measure(INV, [sys.executable, str(program), *args], str(target), **options)
        assert contract.validate(r, 'run benchmark custom') == []
        json.dumps(r)
        return r
    return go


def test_a_right_answer_checks_with_its_time_and_memory(run):
    r = run("import time; x = bytearray(80 << 20); time.sleep(.6); print('ok')")
    assert (r['status'], r['exit_code'], r['checked'], r['problem']) == ('ok', 0, True, None)
    assert r['result']['similarity_pct'] == 100 and .6 <= r['result']['run_s'] < 30
    if sys.platform != 'darwin': assert 80 <= r['result']['process_memory_mb'] < 400


@pytest.mark.skipif(sys.platform == 'darwin', reason='the memory of a process is not read on macOS')
def test_the_memory_counts_the_children_of_the_program(run):
    """a launcher (uv run, a venv python on Windows, a shell script) is small: the model is in its child"""
    child = "import time; x = bytearray(120 << 20); time.sleep(.8)"
    r = run(f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}]); print('ok')")
    assert r['result']['process_memory_mb'] >= 120


def test_a_wrong_answer_runs_well_but_does_not_check(run):
    r = run("print('no')")
    assert (r['status'], r['checked'], r['problem']) == ('ok', False, None) and 'mismatch' in r['check']


def test_the_minimum_similarity_is_the_callers(run):
    code, expected = "print('one two three five')", 'one two three four'
    assert run(code, expected, compare='words', min_similarity_pct=75)['checked'] is True
    r = run(code, expected, compare='words', min_similarity_pct=76)
    assert r['checked'] is False and r['result']['similarity_pct'] == 75 and '76' in r['check']


def test_a_near_miss_is_not_rounded_into_a_match(run):
    """99.999% shown as 100.0 beside checked=false would contradict itself"""
    r = run("print('a' * 99999 + 'b')", 'a' * 100000)
    assert r['checked'] is False and r['result']['similarity_pct'] == 99.99


def test_exact_compares_the_bytes(run):
    assert run("print('ok', end='')", 'ok', compare='exact')['checked'] is True
    r = run("print('ok', end=' ')", 'ok', compare='exact')
    assert r['checked'] is False and r['result']['similarity_pct'] is None and r['min_similarity_pct'] is None


def test_a_failure_says_why(run):
    r = run("import sys; print('partial'); sys.exit('RuntimeError: CUDA out of memory')")
    assert (r['status'], r['exit_code'], r['error_class'], r['checked']) == ('error', 1, 'out_of_memory', False)
    assert 'out of memory' in r['problem'] and r['hint'] and 'not compared' in r['check']


def test_a_right_answer_of_a_program_that_failed_does_not_check(run):
    assert run("import sys; print('ok', flush=True); sys.exit(3)")['checked'] is False


@pytest.mark.skipif(os.name == 'nt', reason='signals')
def test_a_program_killed_by_the_system_has_a_code_the_contract_accepts(run):
    """Python gives -9 for a program the kernel killed (often for lack of memory); a shell gives 137"""
    r = run('import os; os.kill(os.getpid(), 9)')
    assert r['exit_code'] == 137 and 'signal 9' in r['problem']


def test_past_the_time_limit_the_program_and_its_children_end(run, tmp_path):
    pid_file = tmp_path / 'pid'
    code = ("import subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    t = time.time(); r = run(code, timeout_s=2)
    assert time.time() - t < 30
    assert (r['status'], r['error_class'], r['exit_code']) == ('error', 'timeout', sentinel.TIMEOUT_EXIT_CODE) and '--timeout-s' in r['hint']
    pid, end = int(pid_file.read_text()), time.time() + 10
    def gone():
        if not sentinel.process_alive(pid): return True
        try: return open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[0] == 'Z'      # nobody collected it: it no longer runs
        except OSError: return False
    while not gone() and time.time() < end: time.sleep(.1)
    assert gone()


def test_the_input_goes_where_the_command_says_or_at_the_end(run, tmp_path):
    source = tmp_path / 'in.txt'; source.write_text('ok')
    code = "import sys; print(open(sys.argv[int(sys.argv[1]) if sys.argv[1].isdigit() else -1]).read())"
    assert run(code, input=str(source))['checked'] is True
    assert run(code, args=['2', '{input}', '--last'], input=str(source))['checked'] is True


def test_the_program_learns_the_chosen_chip(run, monkeypatch):
    """each runtime has its own name for a chip: gpu.1 here is GPU.0 in one and 1 in another"""
    monkeypatch.setenv('HW_AI_PROBE_DEVICE_CUDA', '7')         # left over from an outer run: this chip has no cuda
    code = ("import os, sys; e = os.environ; print(e['HW_AI_PROBE_DEVICE'], e['HW_AI_PROBE_DEVICE_OPENVINO'], e['HW_AI_PROBE_DEVICE_VULKAN'], "
            "e.get('HW_AI_PROBE_DEVICE_CUDA'), *sys.argv[1:])")
    r = run(code, 'gpu.1 GPU.0 1 None gpu.1 dev=GPU.0 {"a": 1}', args=['{device}', 'dev={openvino}', '{"a": 1}'], device='gpu.1')
    assert r['checked'] is True, r['check']
    assert (r['device'], r['name']) == ('gpu.1', 'Fake Small')


def test_an_answer_in_a_file(run, tmp_path):
    target = tmp_path / 'out' / 'answer.txt'
    code = "import sys; print('log line'); open(sys.argv[1], 'w').write('ok')"
    assert run(code, args=['{answer}'], answer=str(target))['checked'] is True
    assert target.read_text() == 'ok'                                                    # the caller asked for it there: it stays


def test_an_answer_left_by_an_earlier_run_does_not_count(run, tmp_path):
    target = tmp_path / 'answer.txt'; target.write_text('ok')
    r = run("print('did nothing')", answer=str(target))
    assert r['checked'] is False and 'did not write' in r['check'] and target.read_text() == 'ok'


def test_a_checker_of_the_caller_gives_the_similarity(run, tmp_path):
    """an image or a voice needs a comparison this library does not know"""
    checker = tmp_path / 'checker.py'
    checker.write_text("import sys; a, b = (len(open(p).read()) for p in sys.argv[1:]); print('loading'); print(100 * a / b)")
    code = "import sys; open(sys.argv[1], 'w').write('123')"
    options = {'args': ['{answer}'], 'answer': str(tmp_path / 'a.bin'), 'checker': [sys.executable, str(checker)]}
    r = run(code, '1234', min_similarity_pct=70, **options)
    assert r['checked'] is True and r['result']['similarity_pct'] == 75 and r['compare'] == 'checker'
    assert run(code, '1234', min_similarity_pct=80, **options)['checked'] is False
    for broken in ("print('fine')", "print('nan')", "print(140)", "import sys; print(100); sys.exit(1)", ''):
        checker.write_text(broken)
        r = run(code, '1234', min_similarity_pct=70, **options)
        assert (r['status'], r['checked'], r['result']['similarity_pct']) == ('ok', False, None) and 'checker' in r['check'], broken


def test_the_usage_of_every_device_is_kept_while_it_runs(run):
    readings = iter([[usage_row('gpu.1', utilization_pct=1.0, memory_used_mb=100, shared_memory_used_mb=50, temperature_c=40, clock_mhz=300)],
                     [usage_row('gpu.1', utilization_pct=90.0, memory_used_mb=100, shared_memory_used_mb=850, temperature_c=70, clock_mhz=900)]])
    last = [usage_row('gpu.1', utilization_pct=50.0, memory_used_mb=100, shared_memory_used_mb=450, temperature_c=65, clock_mhz=800)]
    r = run("import time; time.sleep(.5); print('ok')", device='gpu.1', usage_fn=lambda inv: next(readings, last), usage_every_s=.1)
    [u] = r['usage']
    assert (u['peak_utilization_pct'], u['peak_temperature_c'], u['peak_clock_mhz']) == (90, 70, 900) and 50 <= u['mean_utilization_pct'] < 90
    assert (u['shared_memory_used_before_mb'], u['peak_shared_memory_used_mb']) == (50, 850)
    assert r['result']['device_memory_mb'] == 800 and r['sample_count'] >= 2


def test_a_memory_peak_between_two_readings_counts():
    """the RAM is read every quarter of a second: a program that took it and gave it back in between looked smaller than it is"""
    assert run_memory.process_peak_mb([(100, 100), (90, 180)]) == 180 and run_memory.process_peak_mb([(200, 120)]) == 200


def test_a_sensor_that_fails_does_not_stop_the_benchmark(run):
    def broken(inv): raise OSError('no sensor')
    r = run("print('ok')", usage_fn=broken)
    assert r['checked'] is True and r['usage'] == [] and r['sample_count'] == 0 and r['result']['device_memory_mb'] is None


def test_the_program_does_not_wait_for_the_keyboard(run):
    r, w = os.pipe(); saved = os.dup(0); os.dup2(r, 0)                                    # a terminal where nobody types
    try: assert run("import sys; print(sys.stdin.read() or 'ok')", timeout_s=5)['checked'] is True
    finally: os.dup2(saved, 0); [os.close(x) for x in (r, w, saved)]


def test_the_output_hides_the_home_folder(run, monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path)); monkeypatch.setenv('USERPROFILE', str(tmp_path))
    r = run(f"import sys; sys.exit({str(tmp_path / 'secret')!r})")
    assert str(tmp_path) not in json.dumps(r) and '~' in r['problem']


@pytest.mark.parametrize('options, word', [
    ({'device': 'gpu.9'}, 'unknown device'), ({'args': ['{device}']}, '{device}'), ({'args': ['{cuda}'], 'device': 'gpu.1'}, 'cuda'),
    ({'args': ['{input}']}, '{input}'), ({'args': ['{answer}']}, '{answer}'), ({'input': 'no_such_file'}, 'input'),
    ({'compare': 'magic'}, 'compare'), ({'min_similarity_pct': 101}, 'similarity'), ({'min_similarity_pct': 0}, 'similarity'),
    ({'compare': 'exact', 'min_similarity_pct': 90}, 'exact'), ({'timeout_s': 0}, 'timeout'), ({'timeout_s': float('nan')}, 'timeout'), ({'timeout_s': 1e9}, 'timeout'), ({'answer': os.path.dirname(__file__)}, 'folder'),
    ({'checker': ['x']}, 'checker'), ({'checker': ['x'], 'answer': 'a', 'compare': 'words'}, 'checker'), ({'expected': ''}, 'empty')])
def test_a_wrong_call_is_refused_before_running(run, tmp_path, options, word):
    """a wrong option found after an hour of model loses the hour"""
    ran = tmp_path / 'ran'
    with pytest.raises(Error) as e: run(f"open({str(ran)!r}, 'w')", **options)
    assert word in e.value.message and e.value.hint and not ran.exists()


def test_the_answer_never_overwrites_the_expected_one(run, tmp_path):
    with pytest.raises(Error) as e: run("print('x')", answer=str(tmp_path / 'expected.txt'))
    assert 'expected' in e.value.message


def test_a_command_that_does_not_exist_is_an_error_with_a_hint(tmp_path):
    expected = tmp_path / 'e'; expected.write_text('ok')
    for command in (['no-such-program-here'], [], 'python x.py'):
        with pytest.raises(Error) as e: custom.measure(INV, command, str(expected), usage_fn=lambda inv: [])
        assert e.value.hint


@pytest.mark.skipif(os.name == 'nt', reason='sessions')
def test_past_the_time_limit_a_child_in_its_own_session_ends_too(run, tmp_path):
    """some launchers start the real program in another session: it kept the memory of the chip after the run was said to be stopped"""
    pid_file = tmp_path / 'pid'
    code = ("import subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    run(code, timeout_s=2); time.sleep(.5)
    pid = int(pid_file.read_text())
    if sentinel.process_alive(pid):
        with open(f'/proc/{pid}/stat') as f: assert f.read().rsplit(')', 1)[1].split()[0] == 'Z'


def test_a_similarity_right_at_the_minimum_passes_and_shows_the_same_number(run, tmp_path):
    checker = tmp_path / 'c.py'; checker.write_text('print(64.1)')
    r = run("import sys; open(sys.argv[1], 'w').write('x')", args=['{answer}'], answer=str(tmp_path / 'a'), checker=[sys.executable, str(checker)], min_similarity_pct=64.1)
    assert r['checked'] is True and r['result']['similarity_pct'] == 64.1


def test_an_answer_too_long_to_compare_does_not_check(run, monkeypatch):
    from hw_ai_probe import compare
    monkeypatch.setattr(compare, 'MAX_TABLE', 10)
    r = run("print('a' * 100)", 'b' * 100)
    assert (r['status'], r['checked']) == ('ok', False) and 'too long' in r['check']


@pytest.mark.skipif(os.name == 'nt', reason='the change time of a file is its creation time there')
def test_an_answer_copied_with_the_same_date_was_written(run, tmp_path):
    source = tmp_path / 'made.txt'; source.write_text('ok')
    code = f"import shutil, sys; shutil.copy2({str(source)!r}, sys.argv[1])"
    for _ in range(2): assert run(code, args=['{answer}'], answer=str(tmp_path / 'a.txt'))['checked'] is True


def report(value): return f"import os, time; time.sleep(.2); open(os.environ['HW_AI_PROBE_WORK_TIME_FILE'], 'w').write({value!r}); print('ok')"


def test_the_program_may_report_the_time_of_the_work_alone(run):
    """run_s has the loading of the model, which weighs little in a long job: only the program knows when the work began"""
    r = run(report('0.125\n'))
    assert r['result']['reported_work_s'] == .125 and r['checked'] is True and 'note' not in r
    r = run("print('ok')")
    assert r['result']['reported_work_s'] is None and 'note' not in r


@pytest.mark.parametrize('value', ['fast', '-1', '0', 'nan', '9999', ''])
def test_a_reported_time_that_cannot_be_true_does_not_count_and_says_so(run, value):
    """milliseconds written as seconds would rank a chip a thousand times slower"""
    r = run(report(value))
    assert r['result']['reported_work_s'] is None and 'HW_AI_PROBE_WORK_TIME_FILE' in r['note'] and r['checked'] is True


def test_nothing_is_left_of_the_reported_time(run, tmp_path, monkeypatch):
    import tempfile
    scratch = tmp_path / 'scratch'; scratch.mkdir(); monkeypatch.setattr(tempfile, 'tempdir', str(scratch))
    assert run(report('0.1'))['result']['reported_work_s'] == .1 and list(scratch.iterdir()) == []
