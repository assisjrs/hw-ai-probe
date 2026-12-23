"""The list of mutants (tests/mutants/mutants.py) follows the code. The suite does not run the mutants, so without this guard a refactor
would leave them pointing at a line that is gone, and nobody would know until the next run of the tool."""
import importlib.util, os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def _tool():
    spec = importlib.util.spec_from_file_location('mutants_tool', os.path.join(ROOT, 'tests', 'mutants', 'mutants.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_every_mutant_breaks_a_line_that_is_still_there():
    """the right snippet appears exactly once in its file, the broken one is different, and the tests that must catch it exist"""
    tool = _tool(); assert tool.MUTANTS
    outdated = {m.error: why for m in tool.MUTANTS if (why := tool.outdated(m, ROOT))}
    assert not outdated, f'update these mutants in tests/mutants/mutants.py: {outdated}'
