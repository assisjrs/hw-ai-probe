"""The package: version in a single source, the two commands, the minimum Python, the third-party notices of each plugin and the
pointers from AI tools to AGENTS.md. Only what can break from an innocent change elsewhere; the wording of the documents and the
pyproject mirror are left to review (twine check and the CI package job verify the built package)."""
import os, re

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
BACKENDS = os.path.join(ROOT, 'hw_ai_probe', 'inventory', 'backends')


def _text(rel):
    return open(os.path.join(ROOT, *rel.split('/')), encoding='utf-8').read()


def test_every_plugin_appears_in_the_third_party_notices():
    """every backend uses something from a third party (runtime, driver, system program); a new plugin with no line in the notices is a
    forgotten license. The plugins come from the folder, so the rule grows with them"""
    notices = _text('THIRD_PARTY_NOTICES.md')
    plugins = sorted(a[:-3] for a in os.listdir(BACKENDS) if a.endswith('.py') and not a.startswith('_'))
    assert len(plugins) >= 5, plugins
    missing = [p for p in plugins if f'backend `{p}`' not in notices]
    assert not missing, f'plugins with no line in THIRD_PARTY_NOTICES.md: {missing}'


def test_code_and_tests_run_on_the_minimum_python():
    """pyproject asks for Python >= 3.10, but a guard once imported tomllib (3.11+). Every .py of the package and of the
    tests compiles with the grammar of the minimum Python and uses no name that only exists after it, unless inside a try (with a
    fallback). It does not replace running on a real 3.10 (CI runs on the minimum): the newer parser accepts things 3.10 would not"""
    import ast, re
    minimum = tuple(int(x) for x in re.search(r'requires-python\s*=\s*">=(\d+)\.(\d+)"', open(os.path.join(ROOT, 'pyproject.toml'),
                                                                                              encoding='utf-8').read()).groups())
    new_items = {'tomllib', 'ExceptionGroup', 'BaseExceptionGroup', 'StrEnum', 'TaskGroup', 'Self', 'LiteralString', 'Never', 'TypeVarTuple',
             'assert_never', 'reveal_type', 'UTC', 'override', 'batched'}          # standard library names that appeared after 3.10
    issues = []
    for folder in ('hw_ai_probe', 'tests'):
        for dirpath, _, paths in os.walk(os.path.join(ROOT, folder)):
            for a in paths:
                if not a.endswith('.py'): continue
                filepath = os.path.join(dirpath, a); source = open(filepath, encoding='utf-8').read()
                try: tree = ast.parse(source, feature_version=minimum)
                except SyntaxError as e: issues.append(f'{filepath}: syntax newer than {minimum}: {e}'); continue
                protected = {id(n) for t in ast.walk(tree) if isinstance(t, ast.Try) for b in t.body for n in ast.walk(b)}
                for node in ast.walk(tree):
                    if id(node) in protected: continue
                    if isinstance(node, ast.Import): names = [x.name.split('.')[0] for x in node.names]
                    elif isinstance(node, ast.ImportFrom): names = [(node.module or '').split('.')[0]] + [x.name for x in node.names]
                    elif isinstance(node, ast.Attribute): names = [node.attr]
                    else: continue
                    if set(names) & new_items: issues.append(f'{filepath}:{node.lineno}: uses {sorted(set(names) & new_items)} (newer than Python {minimum})')
    assert not issues, issues


def test_the_package_version_has_a_single_source():
    """the version lives only in the code's VERSION: pyproject reads it from there (dynamic) and has no number of its own, which has
    fallen behind the code before; __version__ is the same value, the Python convention"""
    import re
    import hw_ai_probe
    text = open(os.path.join(ROOT, 'pyproject.toml'), encoding='utf-8').read()
    project = text.split('[project]')[1].split('\n[')[0]
    assert not re.search(r'^version\s*=', project, re.M)                    # in the [project] section, no fixed number
    assert re.search(r'^dynamic\s*=\s*\["version"\]', text, re.M)
    attr = re.search(r'^version\s*=\s*\{attr\s*=\s*"hw_ai_probe\.(\w+)"\}', text.split('[tool.setuptools.dynamic]')[1], re.M).group(1)
    assert hasattr(hw_ai_probe, attr), f'pyproject reads hw_ai_probe.{attr}, which does not exist: the build breaks'
    publish = open(os.path.join(ROOT, '.github', 'workflows', 'publish.yml'), encoding='utf-8').read()
    assert f"^{attr} = '" in publish, f'publish.yml must write the release version into {attr}'
    version = getattr(hw_ai_probe, attr)
    assert hw_ai_probe.__version__ == version and re.fullmatch(r'\d+\.\d+\.\d+(rc\d+)?', version)


POINTERS = ('CLAUDE.md', 'GEMINI.md', '.github/copilot-instructions.md')


def test_every_ai_tool_finds_agents_md():
    """AGENTS.md is the single source of the rules; the tools that look for a file of their own (Claude Code, Gemini CLI, GitHub
    Copilot) have a short pointer to it, with no rule of their own that could diverge"""
    for name in POINTERS:
        filepath = os.path.join(ROOT, name)
        assert os.path.exists(filepath), f'{name} is missing'
        text = open(filepath, encoding='utf-8').read()
        assert 'AGENTS.md' in text, f'{name} does not point to AGENTS.md'
        assert len(text.splitlines()) <= 8, f'{name} has rules of its own: the rules live in AGENTS.md'


def test_the_commands_are_the_full_name_and_the_short_alias():
    """hw-ai-probe is the single name (documentation, scripts, agents); hw is the everyday alias; both call the same console"""
    section = re.search(r'^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)', _text('pyproject.toml'), re.M | re.S).group(1)
    assert dict(re.findall(r'^([\w-]+)\s*=\s*"([^"]+)"', section, re.M)) == {'hw-ai-probe': 'hw_ai_probe.__main__:main',
                                                                          'hw': 'hw_ai_probe.__main__:main'}


def test_the_published_skill_is_the_packaged_one():
    """the package ships hw_ai_probe/agent_skill.md (get skill reads it); tools that install skills from GitHub (gh skill, npx skills)
    read skills/<name>/SKILL.md, the Agent Skills layout, and copy only that folder: the two must be the same file, so an edit to
    only one of them breaks here. A SKILL.md at the root would make those tools copy the whole repository as the skill"""
    published = _text('skills/hw-ai-probe/SKILL.md'); packaged = _text('hw_ai_probe/agent_skill.md')
    assert published == packaged, 'skills/hw-ai-probe/SKILL.md and hw_ai_probe/agent_skill.md differ: copy the edited one over the other'
    import subprocess
    files = subprocess.run(['git', '-C', ROOT, 'ls-files', '-co', '--exclude-standard'], capture_output=True, text=True).stdout.split('\n')
    skills = sorted(f for f in files if os.path.basename(f).lower() == 'skill.md')
    assert skills in ([], ['skills/hw-ai-probe/SKILL.md']), f'one discoverable SKILL.md only, or the tools copy the wrong folder: {skills}'
    data = re.search(r'^\[tool\.setuptools\.package-data\]\s*$(.*?)(?=^\[|\Z)', _text('pyproject.toml'), re.M | re.S).group(1)
    assert '"agent_skill.md"' in data, 'pyproject package-data must ship hw_ai_probe/agent_skill.md'
