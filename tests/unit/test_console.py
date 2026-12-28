"""The command-line console, all in English: commands, help, errors and JSON (what other people and machines deal with):
<verb> <resource> [name...] [--option value] [-o json] [-- command...]. The console knows nothing about hardware (another
program can reuse it); the JSON output is stable for an AI to read,
and every error says what to do."""
import json
import sys

import pytest

from hw_ai_probe.console import Console, Error


@pytest.fixture
def con():
    c = Console('test', '1.2.3', 'test console')

    @c.command('get', 'chips', 'list the chips', aliases=('chip',))
    def _chips(names, options, rest):
        rows = [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}, {'id': 'cpu', 'type': 'cpu', 'memory_gb': None}]
        return [l for l in rows if not names or l['id'] in names]

    @c.command('describe', 'chip', 'one chip in detail', options=('detail',))
    def _describe_devices(names, options, rest):
        if not names: raise Error('missing chip name', 'list the names with: test get chips')
        return {'id': names[0], 'backends': ['cuda', 'vulkan'], 'detail': options.get('detail', False)}

    @c.command('exec', 'chip', 'runs a command on the chip', options=('timeout',), takes_command=True)
    def _exec(names, options, rest):
        return {'chip': names[0], 'timeout': options.get('timeout'), 'command': rest}

    return c


def _run_cmd(con, capsys, *argv):
    exit_code = con.run(list(argv)); out = capsys.readouterr(); return exit_code, out.out, out.err


def test_get_lists_as_a_table_with_a_header(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'get', 'chips')
    rows = out.strip().split('\n')
    assert exit_code == 0 and rows[0].split() == ['ID', 'TYPE', 'MEMORY_GB'] and rows[1].split() == ['gpu0', 'gpu', '8']
    assert rows[2].split() == ['cpu', 'cpu', '-']                                # empty becomes '-'


def test_json_is_the_data_as_is(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'get', 'chips', 'gpu0', '-o', 'json')
    assert exit_code == 0 and json.loads(out) == [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]


def test_resource_alias(con, capsys):
    assert _run_cmd(con, capsys, 'get', 'chip')[0] == 0


def test_describe_shows_key_and_value_and_the_options_arrive(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'describe', 'chip', 'gpu0', '--detail')
    assert exit_code == 0 and 'backends:' in out and 'cuda, vulkan' in out and 'detail:' in out and 'True' in out


def test_everything_after_the_double_dash_goes_through_whole(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'exec', 'chip', 'gpu0', '--timeout', '30', '-o', 'json', '--', 'python', 'x.py', '-o', 'y')
    assert exit_code == 0 and json.loads(out) == {'chip': 'gpu0', 'timeout': '30', 'command': ['python', 'x.py', '-o', 'y']}


def test_error_says_what_to_do_and_exits_with_2(con, capsys):
    exit_code, out, err = _run_cmd(con, capsys, 'describe', 'chip')
    assert exit_code == 2 and 'error: missing chip name' in err and 'hint: list the names with: test get chips' in err


def test_error_in_json_goes_to_the_output(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'describe', 'chip', '-o', 'json')
    assert exit_code == 2 and json.loads(out) == {'error': 'missing chip name', 'hint': 'list the names with: test get chips'}


def test_unknown_command_suggests_api_resources(con, capsys):
    exit_code, _, err = _run_cmd(con, capsys, 'get', 'nothing')
    assert exit_code == 2 and 'unknown command: get nothing' in err and 'test api-resources' in err


def test_api_resources_lists_verbs_and_resources(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'api-resources', '-o', 'json')
    assert exit_code == 0 and {'verb': 'get', 'resource': 'chips', 'aliases': ['chip'], 'help': 'list the chips'} in json.loads(out)


def test_version_and_help(con, capsys):
    assert json.loads(_run_cmd(con, capsys, 'version', '-o', 'json')[1]) == {'name': 'test', 'version': '1.2.3'}
    exit_code, out, _ = _run_cmd(con, capsys, 'help')
    assert exit_code == 0 and 'test console' in out and 'get chips' in out and 'Usage:' in out
    assert _run_cmd(con, capsys)[0] == 0                                              # with nothing: the help


def test_unknown_output_format_is_an_error(con, capsys):
    exit_code, _, err = _run_cmd(con, capsys, 'get', 'chips', '-o', 'xml')
    assert exit_code == 2 and 'unknown output format: xml' in err and 'json' in err and 'table' in err


def test_unexpected_failure_becomes_an_error_with_the_type(con, capsys):
    @con.command('get', 'broken', 'always fails')
    def _q(names, options, rest): raise ValueError('bad')
    exit_code, out, _ = _run_cmd(con, capsys, 'get', 'broken', '-o', 'json')
    assert exit_code == 1 and json.loads(out)['error'] == 'ValueError: bad'


@pytest.fixture
def con2():
    c = Console('prog', '1.0', 'test console')

    @c.command('get', 'chips', 'list the chips', aliases=('chip',), columns=('id', 'type'),
               fields={'id': 'generic device id', 'type': 'cpu, gpu or npu', 'memory_gb': 'dedicated memory'})
    def _chips(names, options, rest):
        return [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]

    @c.command('describe', 'chip', 'one chip', fields={'id': 'generic device id', 'backends': 'cuda, openvino…'})
    def _d(names, options, rest): return {'id': names[0]}
    return c


def test_table_shows_the_default_columns_and_wide_shows_all(con2, capsys):
    exit_code, out, _ = _run_cmd(con2, capsys, 'get', 'chips')
    assert out.split('\n')[0].split() == ['ID', 'TYPE']
    exit_code, out, _ = _run_cmd(con2, capsys, 'get', 'chips', '-o', 'wide')
    assert out.split('\n')[0].split() == ['ID', 'TYPE', 'MEMORY_GB']
    exit_code, out, _ = _run_cmd(con2, capsys, 'get', 'chips', '-o', 'json')
    assert json.loads(out) == [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]        # json always brings everything


def test_the_default_columns_may_depend_on_the_rows():
    """a table whose columns depend on the data (e.g. one column per size present in some row): columns may be a function of the rows"""
    from hw_ai_probe.console import table
    rows = [{'id': 'a', 'x_2': 1, 'z': 0}, {'id': 'b', 'x_1': 2, 'z': 0}]
    out = table(rows, lambda rs: ['id', *sorted({k for r in rs for k in r if k.startswith('x_')})])
    assert out.splitlines()[0].split() == ['ID', 'X_1', 'X_2'] and out.splitlines()[1].split() == ['a', '-', '1']


def test_wide_keeps_the_order_of_columns_that_depend_on_the_rows(capsys):
    """-o wide put the keys in the order the rows first showed them: a column only a later row had (a size below the first row's band)
    went to the end of the table. When the columns are a function of the rows, wide shows them first, in their order, then the rest"""
    c = Console('prog', '1.0', 'test console')
    cols = lambda rs: ['id', *sorted({k for r in rs for k in r if k.startswith('x_')})]

    @c.command('get', 'chips', 'list the chips', columns=cols)
    def _chips(names, options, rest): return [{'id': 'a', 'x_2': 1, 'z': 0}, {'id': 'b', 'x_1': 2, 'z': 0}]

    @c.command('run', 'thing', 'nested tables', columns={'chips': cols})
    def _thing(names, options, rest): return {'chips': _chips(names, options, rest)}
    _, out, _ = _run_cmd(c, capsys, 'get', 'chips', '-o', 'wide')
    assert out.split('\n')[0].split() == ['ID', 'X_1', 'X_2', 'Z']
    _, out, _ = _run_cmd(c, capsys, 'run', 'thing', '-o', 'wide')
    assert out.split('\n')[1].split() == ['ID', 'X_1', 'X_2', 'Z']


def test_no_headers(con2, capsys):
    exit_code, out, _ = _run_cmd(con2, capsys, 'get', 'chips', '--no-headers')
    assert out.strip().split() == ['gpu0', 'gpu']


def test_explain_lists_the_fields_of_the_resource(con2, capsys):
    exit_code, out, _ = _run_cmd(con2, capsys, 'explain', 'chips', '-o', 'json')
    assert exit_code == 0 and json.loads(out) == {'resource': 'chips', 'commands': ['get chips', 'describe chip'],
                                            'fields': {'id': 'generic device id', 'type': 'cpu, gpu or npu', 'memory_gb': 'dedicated memory',
                                                       'backends': 'cuda, openvino…'}}
    exit_code, out, _ = _run_cmd(con2, capsys, 'explain', 'chip', '-o', 'json')                # the alias and the singular too
    assert json.loads(out)['resource'] == 'chips'
    exit_code, _, err = _run_cmd(con2, capsys, 'explain', 'nothing')
    assert exit_code == 2 and 'prog api-resources' in err


def test_completion_powershell_and_bash(con2, capsys):
    exit_code, out, _ = _run_cmd(con2, capsys, 'completion', 'powershell')
    assert exit_code == 0 and 'Register-ArgumentCompleter' in out and "'get'" in out and "'chips'" in out and 'prog' in out
    assert 'Tab completion' in out and 'completar' not in out          # the output is English, comment included
    exit_code, out, _ = _run_cmd(con2, capsys, 'completion', 'bash')
    assert 'Tab completion' in out and 'completar' not in out
    assert exit_code == 0 and 'complete -o default -F' in out and 'chips' in out
    exit_code, _, err = _run_cmd(con2, capsys, 'completion', 'fish')
    assert exit_code == 2 and 'powershell' in err


def test_completion_without_a_shell_says_the_shell_is_missing(con2, capsys):
    """completion with no shell said 'unsupported shell: ' (an empty name), as if a shell had been given; like explain without a
    resource, it is a missing argument"""
    exit_code, _, err = _run_cmd(con2, capsys, 'completion')
    assert exit_code == 2 and 'error: missing shell' in err and 'unsupported' not in err and 'completion powershell' in err


def test_output_is_always_the_format(con, capsys):
    """--output is only the format (the file to write to is --file); a path after --output is a format error"""
    assert _run_cmd(con, capsys, 'get', 'chips', '--output', 'json')[1].lstrip().startswith('[')
    exit_code, _, err = _run_cmd(con, capsys, 'get', 'chips', '--output', 'x/y.json')
    assert exit_code == 2 and 'unknown output format' in err


def test_list_of_dicts_in_the_table_becomes_name_and_value(con, capsys):
    @con.command('get', 'items', 'list')
    def _i(names, options, rest): return [{'id': 'a', 'backends': [{'name': 'cuda', 'index': 0}, {'name': 'ov', 'device': 'GPU.1'}]}]
    assert 'cuda:0, ov:GPU.1' in _run_cmd(con, capsys, 'get', 'items')[1]


def test_version_also_as_an_option(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, '--version', '-o', 'json')
    assert exit_code == 0 and json.loads(out) == {'name': 'test', 'version': '1.2.3'}


def test_help_after_the_command_shows_its_help_without_running(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'get', 'chips', '--help')
    assert exit_code == 0 and 'list the chips' in out and 'gpu0' not in out


def test_option_with_equals(con, capsys):
    exit_code, out, _ = _run_cmd(con, capsys, 'exec', 'chip', 'gpu0', '--timeout=30', '-o', 'json', '--', 'x')
    assert exit_code == 0 and json.loads(out)['timeout'] == '30'


def test_unknown_option_is_an_error_when_the_command_declares_its_own(con, capsys):
    """a typo in an option (--timout) used to pass silently and the command ran without it"""
    exit_code, _, err = _run_cmd(con, capsys, 'exec', 'chip', 'gpu0', '--timout', '30')
    assert exit_code == 2 and '--timout' in err and '--timeout' in err
    exit_code, _, _ = _run_cmd(con, capsys, 'get', 'chips', '--anything')      # no declared options: accepts, as before
    assert exit_code == 0


def test_completion_covers_the_name_and_the_aliases(capsys):
    """the short command (hw) completes the same as the full name; if the short one collides on the machine, the full one still works"""
    c = Console('test-full', '1.0', 'x', aliases=('tc',))
    c.command('get', 'chips', 'list')(lambda n, o, r: [])
    ps, sh = c.completion('powershell'), c.completion('bash')
    assert "-CommandName 'test-full', 'tc'" in ps
    assert sh.rstrip().endswith('complete -o default -F _test_full test-full tc')


def test_a_command_after_double_dash_is_an_error_where_nothing_runs_it(con, capsys):
    """get devices -- ls ran the listing and dropped 'ls' in silence: only a command that runs one takes what comes after --"""
    exit_code, out, _ = _run_cmd(con, capsys, 'get', 'chips', '-o', 'json', '--', 'ls')
    e = json.loads(out)
    assert exit_code == 2 and e['error'] == 'unexpected command after --: ls' and 'takes no command' in e['hint']
    exit_code, out, _ = _run_cmd(con, capsys, 'exec', 'chip', 'gpu0', '-o', 'json', '--', 'ls')
    assert exit_code == 0 and json.loads(out)['command'] == ['ls']


def test_the_usage_line_shows_double_dash_only_when_a_command_takes_it(con):
    """the usage line promised [-- command...] in a program where no command runs one"""
    assert '[-- command...]' in con.help()
    c = Console('prog', '1.0', 'x'); c.command('get', 'chips', 'list')(lambda n, o, r: [])
    assert '[-- command...]' not in c.help() and '[--no-headers]' in c.help()


def test_an_unknown_option_names_what_the_command_takes():
    """a command with no options of its own answered 'accepts: none', which reads as if not even -o worked; the hint names its options
    and the ones every command takes"""
    c = Console('prog', '1.0', 'x')
    c.command('get', 'chips', 'list', options=())(lambda n, o, r: [])
    c.command('get', 'runs', 'list', options=('log',))(lambda n, o, r: [])
    for argv, hint in ((['get', 'chips', '--xyz'], 'prog get chips takes no options besides -o and --no-headers'),
                       (['get', 'runs', '--xyz'], 'prog get runs accepts: --log, plus -o and --no-headers')):
        try: c._execute(argv); pytest.fail('an unknown option must be an error')
        except Error as e: assert (e.message, e.hint) == ('unknown option: --xyz', hint)


def _completion_console():
    c = Console('prog', '1.0', 'x')
    c.command('get', 'chips', 'list', aliases=('chip',), options=('log',))(lambda n, o, r: [])
    c.command('run', 'test', 'run one', names=('fast', 'slow'), options=('size_mb', 'file'))(lambda n, o, r: [])
    return c


def _bash_complete(script, line):
    """the words bash offers for the command line (the last word is the one being typed), split as bash splits it: '=' is a word"""
    import re, subprocess
    words = [w for w in re.split(r' |(=)', line) if w is not None]
    words = [w for i, w in enumerate(words) if w or i == len(words) - 1]
    code = (f'{script}\nCOMP_WORDS=({" ".join(repr(w) for w in words)}); COMP_CWORD={len(words) - 1}; _prog; echo "${{COMPREPLY[*]}}"')
    return subprocess.run(['bash', '-c', code], capture_output=True, text=True, check=True).stdout.split()


@pytest.mark.skipif(sys.platform == 'win32', reason='the bash script runs on bash')
def test_bash_completion_goes_past_the_resource():
    """after the resource it offered the resources again (run benchmark <Tab> gave 'benchmark'); explain and completion offered
    nothing. Now: explain takes the resources, completion the shells, a command its names (memory, disk, ai), a '-' its options,
    and -o the formats"""
    sh = _completion_console().completion('bash')
    assert _bash_complete(sh, 'prog run test ') == ['fast', 'slow']
    assert _bash_complete(sh, 'prog run test fast ') == []                    # one name: what follows is not a name again
    assert _bash_complete(sh, 'prog run test --file ') == []                  # an option's value: no names (bash falls back to files)
    assert _bash_complete(sh, 'prog run test --size-mb=') == []
    assert 'complete -o default -F _prog prog' in sh
    assert _bash_complete(sh, 'prog run test -') == ['--size-mb', '--file', '-o', '--no-headers']
    assert _bash_complete(sh, 'prog get chip --') == ['--log', '--no-headers']
    assert _bash_complete(sh, 'prog get chips -o ') == ['table', 'wide', 'json']
    assert _bash_complete(sh, 'prog get chips ') == []
    assert _bash_complete(sh, 'prog explain ') == ['chip', 'chips', 'test']
    assert _bash_complete(sh, 'prog completion ') == ['powershell', 'bash']


def _console_with_options_by_name():
    c = Console('prog', '1.0', 'x')
    c.command('run', 'bench', 'run one', names=('fast', 'slow'), options=('backend', 'file', 'size_mb'),
              options_by_name={'fast': ('size_mb', 'file'), 'slow': ('backend', 'file')})(lambda n, o, r: [])
    return c


SAME_OPTIONS_BY_NAME = (('prog run bench fast -', ['--size-mb', '--file', '-o', '--no-headers']),
                        ('prog run bench slow --', ['--backend', '--file', '--no-headers']),
                        ('prog run bench slow x -', ['--backend', '--file', '-o', '--no-headers']),
                        ('prog run bench -', ['--backend', '--file', '--size-mb', '-o', '--no-headers']))


@pytest.mark.skipif(sys.platform == 'win32', reason='the bash script runs on bash')
def test_bash_completion_offers_the_options_of_the_name_typed():
    """run benchmark disk -<Tab> offered --backend and --seconds, which only the ai benchmark takes (and disk then refused): after a
    name with options of its own, Tab offers those; before the name, all of them"""
    sh = _console_with_options_by_name().completion('bash')
    for line, words in SAME_OPTIONS_BY_NAME: assert _bash_complete(sh, line) == words, line


def _powershell_complete(script, line):
    """the words PowerShell 7 offers for the command line, through its own TabExpansion2 (Windows PowerShell 5.1 does not call a
    native completer for a word that starts with '-')"""
    import shutil, subprocess
    pwsh = shutil.which('pwsh')
    if not pwsh: pytest.skip('PowerShell 7 (pwsh) is not installed')
    code = (f"{script}\nfunction prog {{}}\n"
            f"(TabExpansion2 -inputScript '{line}' -cursorColumn {len(line)}).CompletionMatches | ForEach-Object {{ $_.CompletionText }}")
    return subprocess.run([pwsh, '-NoProfile', '-NonInteractive', '-Command', code], capture_output=True, text=True, check=True).stdout.split()


def test_powershell_completion_offers_the_options_of_the_name_typed():
    """the same words as bash: after a name with options of its own, those; before the name, all of them"""
    ps = _console_with_options_by_name().completion('powershell')
    for line, words in SAME_OPTIONS_BY_NAME: assert _powershell_complete(ps, line) == words, line


def test_powershell_completion_goes_past_the_resource():
    """the same words as bash, after the resource: names, options, formats, resources and shells"""
    ps = _completion_console().completion('powershell')
    assert "'run test' { ,@(@('fast', 'slow'), @('--size-mb', '--file', '-o', '--no-headers')) }" in ps
    assert "'explain' { @('chip', 'chips', 'test') }" in ps and "'completion' { @('powershell', 'bash') }" in ps
    assert "elseif ($parts[$n - 1] -eq '-o') { @('table', 'wide', 'json') }" in ps
    assert "elseif ($parts[$n - 1] -like '-*') { @() }" in ps and "elseif ($n -eq 3) { $c[0] }" in ps


def test_a_text_field_is_printed_raw_in_table_mode_and_kept_in_json(capsys):
    """a command whose answer is a document (the skill) declares which field is the text: the table prints it as is, JSON keeps
    the object"""
    import io
    c = Console('doc', '1.0', 'x')
    c.command('get', 'doc', 'the document', text='content')(lambda n, o, r: {'name': 'd', 'content': '# Title\nline'})
    out = io.StringIO(); assert c.run(['get', 'doc'], output=out) == 0 and out.getvalue() == '# Title\nline\n'
    out = io.StringIO(); assert c.run(['get', 'doc', '-o', 'json'], output=out) == 0 and json.loads(out.getvalue())['name'] == 'd'


def test_redirected_output_in_a_legacy_code_page_stays_readable():
    """on Windows a redirected stdout uses the ANSI code page (cp1252): JSON came out with bytes that are not UTF-8 and text with
    '→' crashed with UnicodeEncodeError. JSON is ASCII (escapes) and text is written as UTF-8"""
    import io
    c = Console('enc', '1.0', 'x')
    c.command('get', 'thing', 'a thing', fields={'name': 'cpu → gpu'})(lambda n, o, r: {'name': 'Júnior × 2 — ok →'})
    for argv in (['get', 'thing', '-o', 'json'], ['get', 'thing'], ['explain', 'thing']):
        raw = io.BytesIO(); out = io.TextIOWrapper(raw, encoding='cp1252', errors='strict')
        assert c.run(argv, output=out, errors=out) == 0, argv
        out.flush(); text = raw.getvalue().decode('utf-8')                 # always valid UTF-8 (JSON: plain ASCII)
        if '-o' in argv: assert text.isascii() and json.loads(text)['name'] == 'Júnior × 2 — ok →'
        else: assert '→' in text


def test_a_value_with_several_lines_stays_on_its_row_in_the_table(capsys):
    """a traceback in 'problem' used to break the table: its lines fell under the other columns. In the table the lines join with
    ' | ' on the row; -o json keeps the text as it is"""
    c = Console('test', '1.2.3', 'test console')

    @c.command('get', 'runs', 'the runs')
    def _runs(names, options, rest):
        return [{'run': 'a', 'problem': 'Traceback (most recent call last):\n  File "x", line 1\nMemoryError: out of memory\n'},
                {'run': 'b', 'problem': None}]

    assert c.run(['get', 'runs']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and lines[1].split(None, 1) == ['a', 'Traceback (most recent call last): | File "x", line 1 | MemoryError: out of memory']
    assert c.run(['get', 'runs', '-o', 'json']) == 0
    assert json.loads(capsys.readouterr().out)[0]['problem'].endswith('MemoryError: out of memory\n')


def test_output_option_accepts_equals_form(con, capsys):
    """--output=json (and --output=wide, --output=xml, --output=) must work the same as --output json"""
    code, out, _ = _run_cmd(con, capsys, 'get', 'chips', 'gpu0', '--output=json')
    assert code == 0 and json.loads(out) == [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]
    code, out, _ = _run_cmd(con, capsys, 'describe', 'chip', '--output=json')
    assert code == 2 and json.loads(out) == {'error': 'missing chip name', 'hint': 'list the names with: test get chips'}
    code, out, _ = _run_cmd(con, capsys, 'get', 'chips', '--output=wide')
    assert code == 0 and 'MEMORY_GB' in out
    code, _, err = _run_cmd(con, capsys, 'get', 'chips', '--output=xml')
    assert code == 2 and 'unknown output format: xml' in err
    code, _, err = _run_cmd(con, capsys, 'get', 'chips', '--output=')
    assert code == 2 and 'missing format after -o' in err


def test_a_command_whose_answer_is_a_failure_exits_with_1(con, capsys):
    """the data comes out whole, and a script still learns from the exit code that something in it failed"""
    @con.command('run', 'check', 'checks something', failed=lambda data: data['failed_count'] > 0)
    def _check(names, options, rest): return {'failed_count': int(names[0])}
    assert _run_cmd(con, capsys, 'run', 'check', '0')[0] == 0
    code, out, err = _run_cmd(con, capsys, 'run', 'check', '2', '-o', 'json'); assert code == 1 and json.loads(out) == {'failed_count': 2} and err == ''
    assert _run_cmd(con, capsys, 'run', 'check', '--help')[0] == 0
