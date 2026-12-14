"""repo_files: the list of project files that the guards walk. A wrong list makes a guard check the wrong files or nothing at all."""
import os, shutil, subprocess

import pytest

from repo_files import repo_files


def _repo(tmp_path, monkeypatch):
    """an empty git repository in tmp_path; git never looks above it (a temp folder inside another repository would be found)"""
    if not shutil.which('git'): pytest.skip('git not found on PATH')
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path.parent))
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    return tmp_path


def test_lists_new_and_added_files_but_not_the_ignored_ones(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    (repo / '.gitignore').write_text('build/\n'); (repo / 'build').mkdir(); (repo / 'build' / 'SKILL.md').write_text('x')
    (repo / 'docs').mkdir(); (repo / 'docs' / 'a.md').write_text('x'); (repo / 'b.py').write_text('x')
    subprocess.run(['git', '-C', str(repo), 'add', 'b.py'], check=True)
    assert sorted(repo_files(str(repo))) == ['.gitignore', 'b.py', 'docs/a.md']


def test_a_name_with_accents_comes_as_the_real_name(tmp_path, monkeypatch):
    """without -z, git quotes it ("decis\\303\\243o.md") and the guard tries to open a file that does not exist"""
    repo = _repo(tmp_path, monkeypatch)
    (repo / 'decisão.md').write_text('x')
    assert repo_files(str(repo)) == ['decisão.md']


def test_a_file_deleted_from_the_disk_is_not_listed(tmp_path, monkeypatch):
    """an added file deleted before the commit stays in the git index; listing it would make a guard open a missing file"""
    repo = _repo(tmp_path, monkeypatch)
    (repo / 'gone.md').write_text('x'); (repo / 'kept.md').write_text('x')
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True); os.remove(repo / 'gone.md')
    assert repo_files(str(repo)) == ['kept.md']


def test_outside_a_repository_the_guard_is_skipped_not_passed(tmp_path, monkeypatch):
    """an empty list would let every guard pass without checking anything (e.g. the suite run from an unpacked source package)"""
    if not shutil.which('git'): pytest.skip('git not found on PATH')
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path.parent))
    with pytest.raises(pytest.skip.Exception, match='not a git repository'): repo_files(str(tmp_path))


def test_without_git_the_guard_is_skipped_with_the_reason(monkeypatch):
    """before, a missing git ended in a FileNotFoundError that did not say what was missing"""
    monkeypatch.setattr(shutil, 'which', lambda *a, **k: None)
    with pytest.raises(pytest.skip.Exception, match='git not found'): repo_files()
