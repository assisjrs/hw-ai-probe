"""The rehearsal of a version removes what it made, however it ends: it used to be done by hand and left hundreds of megabytes behind"""
import importlib.util, json, os, stat, sys, threading, time

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'smoke', 'rehearse.py')
MAKE = "import os, tempfile; open('made', 'w').close(); tempfile.mkdtemp(); print('done')"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location('rehearse_script', PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def plan(*codes):
    """steps that run these pieces of Python in the work folder"""
    return lambda work: [(f'step{i}', [sys.executable, '-c', c], work) for i, c in enumerate(codes)]


def test_only_the_report_the_logs_and_the_wheel_stay(script, tmp_path):
    (tmp_path / 'root').mkdir(); wheel = "import os; os.mkdir('wheel'); open('wheel/x.whl', 'w').close()"
    r = script.rehearse(tmp_path / 'keep', plan(MAKE, wheel), str(tmp_path / 'root'))
    assert r == {'passed': True, 'steps': {'step0': 0, 'step1': 0}, 'cleaned': True} and os.listdir(tmp_path / 'root') == []
    assert sorted(os.listdir(tmp_path / 'keep')) == ['report.json', 'step0.log', 'step1.log', 'x.whl'] and b'done' in (tmp_path / 'keep/step0.log').read_bytes()


def test_a_step_that_fails_stops_the_rest_and_is_cleaned_too(script, tmp_path):
    (tmp_path / 'root').mkdir(); r = script.rehearse(tmp_path / 'keep', plan(MAKE, 'raise SystemExit(3)', MAKE), str(tmp_path / 'root'))
    assert (r['passed'], r['steps'], r['cleaned']) == (False, {'step0': 0, 'step1': 3}, True) and os.listdir(tmp_path / 'root') == []


def test_interrupted_it_ends_the_step_and_cleans(script, tmp_path, monkeypatch):
    """Ctrl+C in the middle of the suite: the step and its children hold files of the folder, and have to go first"""
    (tmp_path / 'root').mkdir(); real, asked = script.subprocess.Popen, []
    child = "import time; f = open('held', 'w'); time.sleep(120)"
    code = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(120)"
    class Interrupted(real):
        def wait(self, timeout=None):
            if asked or self.args[-1] != code: return super().wait(timeout)
            asked.append(1); limit = time.time() + 60
            while not list((tmp_path / 'root').glob('*/held')) and time.time() < limit: time.sleep(.05)
            raise KeyboardInterrupt
    monkeypatch.setattr(script.subprocess, 'Popen', Interrupted)
    with pytest.raises(KeyboardInterrupt): script.rehearse(tmp_path / 'keep', plan(code), str(tmp_path / 'root'))
    assert os.listdir(tmp_path / 'root') == [] and json.loads((tmp_path / 'keep/report.json').read_text())['cleaned'] is True


def test_a_read_only_file_and_one_released_late_are_removed(script, tmp_path):
    """git makes its objects read-only; a process that was just ended still holds its files for a moment"""
    folder = tmp_path / 'work'; folder.mkdir(); (folder / 'object').write_text('x'); os.chmod(folder / 'object', stat.S_IREAD)
    held = open(folder / 'held', 'w'); release = threading.Timer(1, held.close); release.start()
    gone = script.remove(folder, wait_s=20); release.join()                    # its thread would be counted by the test that comes next
    assert gone is True and not folder.exists()


@pytest.mark.skipif(os.name != 'nt', reason='elsewhere an open file can be removed')
def test_what_could_not_be_removed_is_said(script, tmp_path):
    folder = tmp_path / 'work'; folder.mkdir()
    with open(folder / 'held', 'w'): assert script.remove(folder, wait_s=0) is False


def test_the_smoke_test_is_the_one_of_this_repository(script, tmp_path):
    """an older version (--ref v0.6.0) does not have the smoke test inside its package"""
    name, command, _ = script.steps(tmp_path, tmp_path, 'v0.6.0', False, None)[-1]
    [file] = [c for c in command if str(c).endswith('smoke.py')]; assert name == 'smoke' and script.ROOT in file.parents and file.is_file() and '--python' in command
