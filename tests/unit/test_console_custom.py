"""run benchmark custom on the command line (fake inventory)."""
import json, sys

import pytest

from hw_ai_probe import contract
from test_console_inventory import run_cmd


@pytest.fixture
def files(tmp_path):
    (tmp_path / 'in.txt').write_text('One, two'); (tmp_path / 'expected.txt').write_text('one two')
    (tmp_path / 'p.py').write_text("import os, sys; print(open(sys.argv[-1]).read()); print(os.environ.get('HW_AI_PROBE_DEVICE_CUDA'), file=sys.stderr)")
    return tmp_path


def test_run_benchmark_custom(files, capsys):
    argv = ['run', 'benchmark', 'custom', 'gpu.0', '--input', str(files / 'in.txt'), '--expected', str(files / 'expected.txt'), '--compare', 'words',
            '--min-similarity-pct', '90', '--timeout-s', '60', '--file', str(files / 'r.json')]
    code, out, _ = run_cmd(capsys, *argv, '-o', 'json', '--', sys.executable, str(files / 'p.py'))
    r = json.loads(out)
    assert code == 0 and r['checked'] is True and r['device'] == 'gpu.0' and contract.validate(r, 'run benchmark custom') == []
    assert json.loads((files / 'r.json').read_text(encoding='utf-8')) == r
    code, out, _ = run_cmd(capsys, *argv, '--', sys.executable, str(files / 'p.py'))
    assert code == 0 and 'checked: True' in out


def test_the_checker_is_one_quoted_command(files, capsys):
    (files / 'my checker.py').write_text("print(80)")
    argv = ['run', 'benchmark', 'custom', '--expected', str(files / 'expected.txt'), '--answer', str(files / 'a.txt'), '--min-similarity-pct', '80',
            '--checker', f'"{sys.executable}" "{files / "my checker.py"}"', '-o', 'json', '--', sys.executable, '-c',
            "import sys; open(sys.argv[1], 'w').write('x')", '{answer}']
    code, out, _ = run_cmd(capsys, *argv)
    assert code == 0 and json.loads(out)['checked'] is True, out


@pytest.mark.parametrize('extra, word', [
    ([], 'missing command'), (['--', 'x'], '--expected'), (['--expected', '--', 'x'], '--expected'), (['gpu.0', 'cpu.0', '--expected', 'e', '--', 'x'], 'one device'),
    (['--expected', 'e', '--min-similarity-pct', 'high', '--', 'x'], '--min-similarity-pct'), (['--expected', 'e', '--timeout-s', '-1', '--', 'x'], '--timeout-s'),
    (['--expected', 'e', '--size-mb', '3', '--', 'x'], '--size-mb')])
def test_wrong_calls_say_what_to_do(capsys, extra, word):
    code, _, err = run_cmd(capsys, 'run', 'benchmark', 'custom', *extra)
    assert code == 2 and word in err and 'hint:' in err


def test_the_other_benchmarks_still_refuse_a_command(capsys):
    """run benchmark memory -- python x.py must not measure the memory and drop the command in silence"""
    code, _, err = run_cmd(capsys, 'run', 'benchmark', 'memory', '--', 'python', 'x.py')
    assert code == 2 and 'unexpected command after --' in err


@pytest.mark.parametrize('option', ['--expected', '--input', '--answer'])
def test_the_result_never_overwrites_a_file_of_the_run(files, capsys, option):
    paths = {'--expected': files / 'expected.txt', '--input': files / 'in.txt', '--answer': files / 'a.txt'}
    given = [x for k, v in paths.items() for x in (k, str(v))]
    code, _, err = run_cmd(capsys, 'run', 'benchmark', 'custom', *given, '--file', str(paths[option]), '--', sys.executable, '-c', 'pass')
    assert code == 2 and '--file' in err and (files / 'expected.txt').read_text() == 'one two'


def test_a_quoted_path_inside_an_argument_stays_whole():
    from hw_ai_probe import commands
    assert commands._split_command(r'"C:\Program Files\py.exe" c.py --ref="C:\a b\x"', windows=True) == [r'C:\Program Files\py.exe', 'c.py', r'--ref=C:\a b\x']
    assert commands._split_command("'/a b/py' c\\ d.py", windows=False) == ['/a b/py', 'c d.py']


@pytest.mark.skipif(sys.platform == 'win32', reason='signals')
def test_ending_the_command_ends_the_program(files):
    """a scheduler that cancels the command (SIGTERM) left the model running, with no time limit"""
    import os, pathlib, signal, subprocess, time
    from hw_ai_probe import sentinel
    pid_file = files / 'pid'
    code = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    p = subprocess.Popen([sys.executable, '-m', 'hw_ai_probe', 'run', 'benchmark', 'custom', '--expected', str(files / 'expected.txt'), '--', sys.executable, '-c', code],
                         cwd=pathlib.Path(__file__).parents[2], stdout=subprocess.DEVNULL)
    end = time.time() + 40
    while not (pid_file.exists() and pid_file.read_text()) and time.time() < end: time.sleep(.1)
    p.send_signal(signal.SIGTERM); assert p.wait(30) == 128 + signal.SIGTERM
    time.sleep(.3); assert not sentinel.process_alive(int(pid_file.read_text()))
