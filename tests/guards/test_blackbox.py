"""The black-box smoke test follows the CHANGELOG (ADR-0032): a version released without its checks would be deployed with nobody looking
at what it promised, and a script that imports the library or a third-party module would stop working where only the package is installed."""
import ast, os, re, sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
SCRIPT = os.path.join(ROOT, 'tests', 'blackbox', 'blackbox.py')


def _tree():
    with open(SCRIPT, encoding='utf-8') as f: return ast.parse(f.read())


def test_every_version_of_the_changelog_has_a_check_or_a_reason_not_to():
    """the release step that is easy to forget; "Unreleased" owes nothing yet"""
    with open(os.path.join(ROOT, 'CHANGELOG.md'), encoding='utf-8') as f: versions = re.findall(r'^## \[?(\d+\.\d+\.\d+)\]? - ', f.read(), re.M)
    calls = [n for n in ast.walk(_tree()) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'promise']
    exempt = next(ast.literal_eval(n.value) for n in _tree().body if isinstance(n, ast.Assign) and n.targets[0].id == 'NOTHING_TO_SEE')
    promised = {ast.literal_eval(c.args[0]) for c in calls}
    assert len(versions) >= 6 and not set(versions) - promised - exempt.keys(), sorted(set(versions) - promised - exempt.keys())
    assert not promised & exempt.keys()


def test_the_script_imports_only_the_standard_library():
    names = {a.name.split('.')[0] for n in ast.walk(_tree()) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split('.')[0] for n in ast.walk(_tree()) if isinstance(n, ast.ImportFrom)}
    assert names and not names - sys.stdlib_module_names, sorted(names - sys.stdlib_module_names)
