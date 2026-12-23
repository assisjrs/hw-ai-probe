"""The mutation check (tests/mutants/mutants.py) on a small project of its own: a tool that calls a mutant caught when it was not would
give the proof that nobody has. Each case runs the real pytest on a copy, as the tool does."""
import importlib.util, os, shutil, subprocess

import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mutants', 'mutants.py')
CODE = 'def add(a, b): return a + b\n\n\ndef half(a): return a / 2\n'
TESTS = 'def test_add():\n    from calc import add\n    assert add(2, 3) == 5\n'


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location('mutants_tool', PATH); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@pytest.fixture
def project(tmp_path, monkeypatch):
    if not shutil.which('git'): pytest.skip('git not found on PATH')
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path.parent))
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'calc.py').write_text(CODE); (tmp_path / 'test_calc.py').write_text(TESTS); return tmp_path


def _check(tool, project, capsys, *mutants, argv=()):
    """(exit code, what was printed) of the tool with these mutants of calc.py: (right, broken, error)"""
    code = tool.main(list(argv), [tool.Mutant('calc.py', *m, ('test_calc.py',)) for m in mutants], str(project)); return code, capsys.readouterr().out


ADD = ('a + b', 'a - b', 'the sum is a difference')
HALF = ('a / 2', 'a / 3', 'half is a third')


def test_a_mutant_that_a_test_sees_is_caught_and_the_project_is_not_touched(tool, project, capsys):
    code, out = _check(tool, project, capsys, ADD)
    assert code == 0 and 'caught' in out and 'test_add' in out and '1/1' in out
    assert (project / 'calc.py').read_text() == CODE


def test_a_mutant_that_no_test_sees_escapes_and_the_exit_code_says_it(tool, project, capsys):
    code, out = _check(tool, project, capsys, HALF)
    assert code == 1 and 'ESCAPED' in out and HALF[2] in out and '0/1' in out


def test_each_mutant_runs_alone(tool, project, capsys):
    """a mutant left in the copy would make every one after it look caught; one of the same size, run in the same second, would hide
    behind the bytecode of the one before"""
    code, out = _check(tool, project, capsys, ADD, HALF, ('a + b', 'a * b', 'the sum is a product'))
    assert code == 1 and '2/3' in out and out.count('ESCAPED') == 1 and f'ESCAPED   {HALF[2]}' in out


@pytest.mark.parametrize('right', ['a % b', 'return a'])
def test_a_snippet_that_is_not_there_exactly_once_does_not_count_as_caught(tool, project, capsys, right):
    """the code changed and the mutant no longer breaks what it says it breaks"""
    code, out = _check(tool, project, capsys, (right, 'pass', 'an old mutant'))
    assert code == 1 and 'OUTDATED' in out and 'caught   ' not in out


@pytest.mark.parametrize('broken', ['a +', 'nothing_with_this_name'])
def test_code_that_does_not_even_run_is_not_a_caught_mutant(tool, project, capsys, broken):
    """any test fails on a syntax error or a missing name, so that failure proves nothing about the rule"""
    code, out = _check(tool, project, capsys, ('a + b', broken, 'a mutant with a typing mistake'))
    assert code == 1 and 'INVALID' in out


def test_a_module_that_does_not_import_is_not_a_caught_mutant(tool, project, capsys):
    (project / 'test_calc.py').write_text('import calc\n\n\ndef test_add(): assert calc.add(2, 3) == 5\n')
    code, out = _check(tool, project, capsys, ('def half(a): return a / 2', 'half = missing', 'the import breaks'))
    assert code == 1 and 'INVALID' in out


def test_nothing_is_judged_when_the_tests_fail_without_a_mutant(tool, project, capsys):
    """with a test already failing, every mutant would look caught"""
    (project / 'test_calc.py').write_text(TESTS.replace('5', '6'))
    code, out = _check(tool, project, capsys, ADD)
    assert code == 2 and 'without any mutant' in out and 'test_add' in out and 'caught' not in out


def test_the_filter_chooses_the_mutants_and_an_empty_choice_is_an_error(tool, project, capsys):
    """a filter with a typing mistake must not end as "every mutant was caught\""""
    code, out = _check(tool, project, capsys, ADD, HALF, argv=['difference'])
    assert code == 0 and '1/1' in out
    assert _check(tool, project, capsys, ADD, argv=['no such text'])[0] == 2


def test_other_tests_can_be_asked_to_catch_the_mutants(tool, project, capsys):
    """--tests answers whether one test file alone would notice"""
    (project / 'test_other.py').write_text('def test_nothing(): pass\n')
    code, out = _check(tool, project, capsys, ADD, argv=['--tests', 'test_other.py'])
    assert code == 1 and 'ESCAPED' in out
