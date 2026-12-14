"""The package: version in a single source, the two commands, the minimum Python, the third-party notices of each plugin and the
pointers from AI tools to AGENTS.md. Only what can break from an innocent change elsewhere; the wording of the documents and the
pyproject mirror are left to review (twine check and the CI package job verify the built package)."""
import os, re

from repo_files import repo_files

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


SKILL_PATH = 'plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md'


def test_the_published_skill_is_the_packaged_one():
    """the package ships hw_ai_probe/agent_skill.md (get skill reads it); the repository publishes the same skill inside the Claude
    Code plugin, at plugins/hw-ai-probe/skills/hw-ai-probe/SKILL.md, which gh skill and npx skills also find (the Agent Skills layout,
    nested under a prefix). The two must be the same file"""
    assert _text(SKILL_PATH) == _text('hw_ai_probe/agent_skill.md'), f'{SKILL_PATH} and hw_ai_probe/agent_skill.md differ: copy the edited one over the other'
    data = re.search(r'^\[tool\.setuptools\.package-data\]\s*$(.*?)(?=^\[|\Z)', _text('pyproject.toml'), re.M | re.S).group(1)
    assert '"agent_skill.md"' in data, 'pyproject package-data must ship hw_ai_probe/agent_skill.md'


def test_only_one_skill_md_is_discoverable():
    """gh skill and npx skills look for SKILL.md files in the repository and copy the folder of the one they find: a second one
    (anywhere the next push would publish) can make them install the wrong folder. The packaged copy is named agent_skill.md for
    this reason. Its own test, so that without git only this check is skipped"""
    skills = sorted(f for f in repo_files(ROOT) if os.path.basename(f).lower() == 'skill.md')
    assert skills == [SKILL_PATH], f'one discoverable SKILL.md only, or the tools copy the wrong folder: {skills}'


def test_the_claude_code_marketplace_installs_only_the_plugin_folder():
    """/plugin marketplace add assisjrs/hw-ai-probe and /plugin install hw-ai-probe@hw-ai-probe: the marketplace and the plugin
    names match (a mismatch fails as 'Plugin not found'), the source is the plugin folder (a source at the root would copy the
    whole repository into the plugin cache) and the skill sits where Claude Code scans (<plugin>/skills/<name>/SKILL.md)"""
    import json
    market = json.loads(_text('.claude-plugin/marketplace.json'))
    assert market['name'] == 'hw-ai-probe' and market['owner'].get('name') and market.get('description')
    [entry] = market['plugins']
    assert entry['name'] == 'hw-ai-probe' and entry['source'] == './plugins/hw-ai-probe'
    plugin = json.loads(_text('plugins/hw-ai-probe/.claude-plugin/plugin.json'))
    assert plugin['name'] == entry['name'] and plugin.get('description') and 'version' not in plugin   # no version: tracks the commit
    assert os.path.exists(os.path.join(ROOT, *SKILL_PATH.split('/')))
    front = dict(re.findall(r'^(name|description):\s*(.+)$', _text(SKILL_PATH).split('---')[1], re.M))
    assert front['name'] == 'hw-ai-probe' and len(front['description']) <= 1024


def test_npx_skills_is_pointed_at_the_plugin_skills():
    """npx skills add looks in skills/ and in tool folders, and in a marketplace only at skills declared there; skills.sh.json
    points it at the plugin's skills folder, so it does not depend on its fallback recursive search (Claude Code ignores the file)"""
    import json
    paths = json.loads(_text('skills.sh.json'))['paths']
    assert './plugins/hw-ai-probe/skills' in paths
    assert os.path.exists(os.path.join(ROOT, 'plugins', 'hw-ai-probe', 'skills', 'hw-ai-probe', 'SKILL.md'))

