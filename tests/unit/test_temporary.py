"""The temporary folders of the library: gone at the end, and what a process that could not be ended left behind goes in a later use"""
import os, pathlib, subprocess, sys, tempfile, time

import pytest

from hw_ai_probe import benchmark_process, benchmarks, custom, temporary


@pytest.fixture
def ended():
    """the pid of a process that already ended"""
    p = subprocess.Popen([sys.executable, '-c', '']); p.wait(); return p.pid


def leave(root, name, age_s):
    """a folder with a file in it, as a benchmark leaves, last changed this long ago"""
    folder = root / name; folder.mkdir(); (folder / 'result.json').write_text(''); then = time.time() - age_s
    os.utime(folder, (then, then)); return folder


def test_the_folder_says_whose_it_is_and_goes_at_the_end(tmp_path):
    with temporary.folder(root=str(tmp_path)) as f:
        assert os.path.basename(f).startswith(benchmarks.scratch_prefix(os.getpid())) and os.path.isdir(f)
    assert os.listdir(tmp_path) == []


def test_what_an_ended_process_left_is_removed_in_the_next_use(tmp_path, ended):
    """on Windows a process stuck in a driver holds its result file, so its folder cannot go when the benchmark gives up on it"""
    leave(tmp_path, f'hw-ai-probe-{ended}-abc', temporary.STALE_S + 60)
    file = tmp_path / f'hw-ai-probe-{ended}-bench-x.tmp'; file.write_text('x'); os.utime(file, (1, 1))
    with temporary.folder(root=str(tmp_path)) as f: assert os.listdir(tmp_path) == [os.path.basename(f)]


def test_what_may_be_in_use_or_is_not_of_the_library_stays(tmp_path, ended):
    """a folder of a live process, a recent one (its child may still be running) and any other name"""
    old = temporary.STALE_S + 60
    kept = [leave(tmp_path, f'hw-ai-probe-{os.getpid()}-abc', old), leave(tmp_path, f'hw-ai-probe-{ended}-abc', 60),
            leave(tmp_path, 'hw-ai-probe-notes', old), leave(tmp_path, f'mine-hw-ai-probe-{ended}-abc', old), leave(tmp_path, f'{ended}', old)]
    with temporary.folder(root=str(tmp_path)): pass
    assert sorted(os.listdir(tmp_path)) == sorted(k.name for k in kept)


def test_a_leftover_that_cannot_be_removed_does_not_stop_the_benchmark(tmp_path, ended, monkeypatch):
    left = leave(tmp_path, f'hw-ai-probe-{ended}-abc', temporary.STALE_S + 60)
    def refuse(*_, **__): raise PermissionError('in use')
    with monkeypatch.context() as m: m.setattr(temporary.shutil, 'rmtree', refuse); temporary.remove_stale(str(tmp_path))
    assert left.is_dir()


def test_a_temporary_folder_that_cannot_be_listed_is_not_an_error(tmp_path): temporary.remove_stale(str(tmp_path / 'nope'))


def test_a_benchmark_in_its_own_process_removes_what_an_earlier_one_left(ended, monkeypatch):
    left = leave(pathlib.Path(tempfile.gettempdir()), f'hw-ai-probe-{ended}-abc', temporary.STALE_S + 60)
    monkeypatch.setattr(benchmark_process, 'START', "print('{}')"); benchmark_process.run('ai'); assert not left.exists()


def test_the_benchmark_of_a_program_of_the_caller_does_too(ended, tmp_path):
    left = leave(pathlib.Path(tempfile.gettempdir()), f'hw-ai-probe-{ended}-abc', temporary.STALE_S + 60)
    expected = tmp_path / 'expected.txt'; expected.write_text('ok')
    r = custom.measure({'devices': []}, [sys.executable, '-c', "print('ok')"], str(expected), usage_fn=lambda inv: []); assert r['checked'] is True and not left.exists()


def test_the_tests_leave_nothing_in_the_folder_of_the_system(tmp_path_factory):
    """the folders that a test leaves on purpose go with the ones of pytest"""
    assert os.path.realpath(tempfile.gettempdir()).startswith(os.path.realpath(tmp_path_factory.getbasetemp()))
