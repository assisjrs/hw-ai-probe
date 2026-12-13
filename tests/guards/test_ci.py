"""CI on GitHub runs the suite on both official systems (Windows and Linux) and on the minimum Python version
that pyproject promises: the proof a single development machine cannot give (no Python 3.10, no Linux)."""
import os
import re

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def test_ci_runs_on_official_systems_and_minimum_python():
    ci = open(os.path.join(ROOT, '.github', 'workflows', 'tests.yml'), encoding='utf-8').read()
    minimum = re.search(r'requires-python\s*=\s*">=(\d+\.\d+)"', open(os.path.join(ROOT, 'pyproject.toml'), encoding='utf-8').read()).group(1)
    assert 'windows-latest' in ci and 'ubuntu-latest' in ci
    assert f"'{minimum}'" in ci and 'pytest tests' in ci


def test_publishing_comes_from_a_github_release_after_the_tests():
    """publishing to PyPI cannot be undone: only a published GitHub Release triggers it, only with the PUBLISH_PYPI variable on (off
    until the repository is public), only after the suite passes, and with no stored password or token (Trusted Publishing)"""
    pub = open(os.path.join(ROOT, '.github', 'workflows', 'publish.yml'), encoding='utf-8').read()
    trigger = re.search(r'^on:\s*\n((?:[ \t]+.*\n)+)', pub, re.M).group(1)
    assert 'release:' in trigger and 'push' not in trigger and 'pull_request' not in trigger
    assert "vars.PUBLISH_PYPI == 'true'" in pub and 'uses: ./.github/workflows/tests.yml' in pub
    assert 'secrets.' not in pub and 'password' not in pub
