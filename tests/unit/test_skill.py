"""get skill: the agent skill (SKILL.md) ships inside the package, so an agent can read it or have it written where its tool
looks for skills, offline, right after pip install."""
import json, os

from hw_ai_probe import __main__ as main, contract

PACKAGED = os.path.join(os.path.dirname(main.__file__), 'agent_skill.md')


def run_cmd(capsys, *argv):
    exit_code = main.console(collect=lambda: {'devices': []}).run(list(argv)); o = capsys.readouterr(); return exit_code, o.out, o.err


def test_get_skill_json_has_the_front_matter_and_the_whole_text(capsys):
    exit_code, out, _ = run_cmd(capsys, 'get', 'skill', '-o', 'json')
    d = json.loads(out); text = open(PACKAGED, encoding='utf-8').read()
    assert exit_code == 0 and d['name'] == 'hw-ai-probe' and d['description'].startswith('Vendor-agnostic') and d['content'] == text
    assert contract.validate(d, 'get skill') == []


def test_get_skill_as_text_prints_the_markdown_itself(capsys):
    exit_code, out, _ = run_cmd(capsys, 'get', 'skill')
    assert exit_code == 0 and out.rstrip('\n') == open(PACKAGED, encoding='utf-8').read().rstrip('\n')


def test_get_skill_file_writes_it_only_where_asked(capsys, tmp_path):
    target = tmp_path / 'skills' / 'hw-ai-probe' / 'SKILL.md'
    exit_code, out, _ = run_cmd(capsys, 'get', 'skill', '--file', str(target), '-o', 'json')
    d = json.loads(out)
    assert exit_code == 0 and target.read_text(encoding='utf-8') == open(PACKAGED, encoding='utf-8').read()
    assert d['name'] == 'hw-ai-probe' and 'content' not in d and d['file'].endswith('SKILL.md')
    assert contract.validate(d, 'get skill') == [] and [p.name for p in tmp_path.rglob('*') if p.is_file()] == ['SKILL.md']


def test_get_skill_file_without_a_path_is_an_error(capsys):
    exit_code, _, err = run_cmd(capsys, 'get', 'skill', '--file')
    assert exit_code == 2 and 'missing file after --file' in err
