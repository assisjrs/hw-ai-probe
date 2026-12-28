"""Smoke test of an installed hw-ai-probe: what already worked still works, and what this version added works.

It ships in the package, and this one file is also all it takes (Python >= 3.10, standard library only). It runs the commands and the
public Python API of the installed package from a temporary folder (a black box), uses no network and removes what it made. It never
touches the source code or the configuration of the user (ADR-0032, ADR-0045).

    hw-ai-probe run smoke-test                the installed hw-ai-probe, with its own command (--heavy, -o json)
    python -m hw_ai_probe.smoke               the same, with the options below; or python smoke.py, with this file alone
    python smoke.py --python <python>         the one installed in another environment
    python smoke.py --expect 0.5.0            and it must be this version (a deployment)
    python smoke.py --heavy                   also every benchmark on every chip (minutes; run it with the chips idle)
    python smoke.py --baseline <python>       also list what changed since the version installed in that other environment

Each check belongs to the version that brought what it checks (@promise) and runs on that version and on every later one. What
the machine cannot show (no GPU, no runtime) is SKIP, never FAIL; with --heavy, each chip that has a runtime must give a
result. Exit code: 0 all passed, 1 something failed, 2 it could not start."""
import argparse, base64, functools, getpass, hashlib, json, os, pathlib, platform, re, signal, subprocess, sys, tempfile, time

PROMISES = []                                                  # (version, what must work, function, heavy), in the order they are written
NOTHING_TO_SEE = {'0.3.1': 'only the repository and the PyPI page changed, not the package'}   # versions with nothing to check from outside
COMMAND_TIMEOUT_S, HEAVY_TIMEOUT_S, PS_TIMEOUT_S = 180, 1800, 10
DETAIL_SIZE = 600                                              # characters of a failure shown in the summary
SMALL_SIZE_MB = 32                                             # the memory and disk benchmarks run only to see that they work
LOAD_S, BUSY_PCT = 20, 50                                      # a full CUDA load this long must show at least this usage at some reading
SCREEN_STATES = ('on', 'off', 'changed', 'none', None)
PACKAGE = 'hw_ai_probe/'                                       # the files of the library inside the package
CHIP_BENCHMARKS = ('concurrency', 'image', 'video', 'vram')
CHIP_TYPES = ('cpu', 'gpu', 'npu')
MACHINE_LACKS = ('not enough free memory', 'not enough free commit', 'lacks the module')      # the problems of a chip whose runtime is there and still cannot start
NO_ENCODER = 'this ffmpeg was built without it'


class Skip(Exception):
    """this machine cannot show it; the text says what is missing"""


class NotInstalled(Exception):
    """there is no hw-ai-probe to test in this Python; the text says what it answered"""


def promise(version, text, heavy=False):
    """registers a check: something that must work from that version on. The function takes the installed library and raises
    AssertionError (broken) or Skip"""
    def register(f): PROMISES.append((version, text, f, heavy)); return f
    return register


def number(version):
    """'0.5.0rc1' → (0, 5, 0): a release candidate already owes what its version promises"""
    return tuple(int(n) for n in re.match(r'(\d+)\.(\d+)\.(\d+)', version).groups())


def fingerprint(files):
    """12 hexadecimal digits that are the same wherever the same package is installed: only the files of the package itself count, not what
    the installer writes. files: [[path, sha256, ...]]"""
    own = sorted(f'{f[0]} {f[1]}' for f in files if f[0].startswith(PACKAGE))
    return hashlib.sha256('\n'.join(own).encode()).hexdigest()[:12]


def expect(condition, *shown):
    if not condition: raise AssertionError(' | '.join(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str) for x in shown))


def has_proc(): return os.path.isdir('/proc/self')


def parents():
    """[(pid, pid of its parent)] of every process, from /proc or, where there is none (macOS), from ps"""
    if not has_proc():
        try: text = subprocess.run(['ps', '-A', '-o', 'pid=,ppid='], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=PS_TIMEOUT_S).stdout
        except (OSError, subprocess.TimeoutExpired): return []
        return [tuple(map(int, line.split())) for line in text.splitlines()]
    found = []
    for entry in pathlib.Path('/proc').glob('[0-9]*/stat'):
        try: found.append((int(entry.parent.name), int(entry.read_text(errors='replace').rsplit(')', 1)[1].split()[1])))
        except (OSError, IndexError, ValueError): pass                           # it ended while being read
    return found


def descendants(pid):
    """the pids below this one, also the ones in a session of their own"""
    known, found, queue = parents(), [], [pid]
    while queue: parent = queue.pop(); below = [p for p, above in known if above == parent]; found += below; queue += below
    return found


def end_tree(process):
    """ends a process started here with everything it started. Not the one of the library, which may be what is broken"""
    if process.poll() is None:
        if os.name == 'nt': subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, stdin=subprocess.DEVNULL)
        else:
            if has_proc(): process.send_signal(signal.SIGSTOP)                   # stopped, it opens no other between the reading and the end; ps would wait for it
            for pid in descendants(process.pid):
                try: os.kill(pid, signal.SIGKILL)
                except OSError: pass
        process.kill()
    process.wait()
    for stream in (process.stdout, process.stderr):
        if stream: stream.close()


class Library:
    """the hw-ai-probe installed in one Python: runs its commands from the work folder, with a configuration of its own"""
    def __init__(self, python, work, config=None):
        self.python, self.work = os.path.abspath(python), pathlib.Path(work)          # abspath: the Python of a venv is a link, not to be resolved
        self.work.mkdir(parents=True, exist_ok=True); self.count = 0
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('HW_AI_PROBE', 'PYTHON')) or k == 'PYTHONUSERBASE'}
        self.env['HW_AI_PROBE_CONFIG'] = str(self.work / 'config.json')
        temp = self.work / 'temp'; temp.mkdir(exist_ok=True); self.env.update(dict.fromkeys(('TMPDIR', 'TEMP', 'TMP'), str(temp)))      # removed with the rest
        if config: (self.work / 'config.json').write_bytes(pathlib.Path(config).read_bytes())

    def process(self, command, timeout=COMMAND_TIMEOUT_S):
        """(exit code, stdout, stderr, stdout in bytes)"""
        p = subprocess.Popen(command, cwd=self.work, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try: out, err = p.communicate(timeout=timeout)
        except BaseException: end_tree(p); raise                       # past its time, or the test itself was asked to end
        return p.returncode, out.decode('utf-8', 'replace'), err.decode('utf-8', 'replace'), out

    # not isolated (-I): the library may be in the folder of the user, where pip installs when it cannot write in the one of the system
    def run(self, *args, timeout=COMMAND_TIMEOUT_S): return self.process([self.python, '-m', 'hw_ai_probe', *map(str, args)], timeout)

    def data(self, *args, timeout=COMMAND_TIMEOUT_S, code=0):
        """the JSON of a command that must end with this exit code"""
        at = args.index('--') if '--' in args else len(args)
        got, out, err, _ = self.run(*args[:at], '-o', 'json', *args[at:], timeout=timeout)
        expect(got == code, f'{" ".join(map(str, args))}: exit code {got}, expected {code}', out[-DETAIL_SIZE:], err[-DETAIL_SIZE:])
        try: return json.loads(out)
        except ValueError: raise AssertionError(f'{" ".join(map(str, args))}: the output is not JSON: {out[:DETAIL_SIZE]}') from None

    def refuses(self, *args, says=''):
        """an error of the caller: exit code 2, with what is wrong and what to do next"""
        d = self.data(*args, code=2)
        expect(isinstance(d, dict) and d.get('error') and d.get('hint') and says in d['error'], f'{" ".join(map(str, args))}: no clear error', d)

    def api(self, code, *args, timeout=COMMAND_TIMEOUT_S):
        """what a piece of Python that uses the public API prints as JSON"""
        got, out, err, _ = self.process([self.python, '-c', 'import json, sys\n' + code, *map(str, args)], timeout)
        expect(got == 0, err[-DETAIL_SIZE:]); return json.loads(out.splitlines()[-1])

    def obeys(self, data, output):
        f = self.new('data.json'); f.write_text(json.dumps(data), encoding='utf-8')
        wrong = self.api('from hw_ai_probe import contract\nprint(json.dumps(contract.validate(json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2])))', f, output)
        expect(not wrong, f'{output} breaks the contract', wrong)

    def new(self, name):
        """a path in the work folder that does not exist yet"""
        self.count += 1; return self.work / f'{self.count}-{name}'

    @functools.cached_property
    def version(self): return self.api('import hw_ai_probe\nprint(json.dumps(hw_ai_probe.VERSION))')

    @functools.cached_property
    def files(self):
        """[[path in the package's own record, sha256 it says, sha256 on disk or None]] of every file with a sha256 there"""
        rows = self.api('import importlib.metadata as m\nprint(json.dumps([[f.as_posix(), f.hash.value, str(f.locate())] for f in m.distribution("hw-ai-probe").files if f.hash]))')
        def on_disk(path):
            try: return base64.urlsafe_b64encode(hashlib.sha256(pathlib.Path(path).read_bytes()).digest()).decode().rstrip('=')
            except OSError: return None
        return [[name, sha, on_disk(path)] for name, sha, path in rows]

    @functools.cached_property
    def devices(self): return self.data('get', 'devices')


# ---------------- 0.1.0 ----------------

@promise('0.1.0', 'the package is whole and needs no other')
def package(lib):
    d = lib.api('import importlib.metadata as m\nd = m.distribution("hw-ai-probe")\n'
                'print(json.dumps({"requires": d.requires or [], "version": d.version}))')
    expect(d['version'] == lib.version and not d['requires'], d['version'], d['requires'])
    bad = [name for name, sha, disk in lib.files if sha != disk]; expect(lib.files and not bad, 'files missing or changed after the installation', bad)


@promise('0.1.0', 'inventory: devices as type.number, within the contract')
def inventory(lib):
    ids = [d['id'] for d in lib.devices]
    expect('cpu.0' in ids and len(set(ids)) == len(ids) and all(re.fullmatch(r'[a-z]+\.\d+', i) for i in ids), ids)
    lib.obeys(lib.devices, 'get devices'); lib.obeys(lib.data('scan', 'devices'), 'inventory')
    target = lib.new('inventory.json'); d = lib.data('scan', 'devices', '--file', target)
    expect(d['device_count'] == len(json.loads(target.read_text(encoding='utf-8'))['devices']), d)
    expect(lib.data('describe', 'device', 'cpu.0')['id'] == 'cpu.0')


@promise('0.1.0', 'live usage of the memory, the CPU and each chip')
def usage(lib):
    rows = lib.data('get', 'usage'); lib.obeys(rows, 'get usage')
    expect({'memory', 'cpu.0'} <= {r['device'] for r in rows}, rows)
    expect(all(0 <= r['utilization_pct'] <= 100 for r in rows if r['utilization_pct'] is not None), rows)


@promise('0.1.0', 'memory and disk benchmarks that check themselves')
def light_benchmarks(lib):
    folder = lib.new('disk'); folder.mkdir()
    for name, more in (('memory', ()), ('disk', ('--folder', folder))):
        d = lib.data('run', 'benchmark', name, '--size-mb', SMALL_SIZE_MB, *more)
        expect(d['checked'] is True and all(v > 0 for k, v in d['result'].items() if k.endswith('_s')), d); lib.obeys(d, f'run benchmark {name}')
    expect(not any(folder.iterdir()), 'the disk benchmark left files behind')


@promise('0.1.0', 'the declared AI capability of each chip')
def capability(lib): lib.obeys(lib.data('get', 'capability'), 'get capability')


@promise('0.1.0', 'run sentinel: a run that ends well and one that fails')
def runs(lib):
    log = lib.new('runs.jsonl'); write_log(lib, log)
    d = lib.data('get', 'health', '--log', log); lib.obeys(d, 'get health')
    expect((d['run_count'], d['ok_count'], d['error_count'], d['healthy']) == (2, 1, 1, False), d)
    rows = lib.data('get', 'runs', '--log', log); lib.obeys(rows, 'get runs')
    expect({r['run']: r.get('error_class') for r in rows} == {'good': None, 'bad': 'out_of_memory'}, rows)
    lib.obeys(lib.data('logs', 'run', 'bad', '--log', log), 'logs run')


def write_log(lib, log):
    """a log with the run 'good' and the run 'bad', which ran out of memory"""
    code = lib.api('from hw_ai_probe import sentinel\nwith sentinel.Run(sys.argv[1], "good", expected_s=30) as run: run.heartbeat("half")\n'
                   'print(json.dumps(sentinel.watch_process(sys.argv[1], "bad", [sys.executable, "-c", "import sys; print(\'CUDA out of memory\'); sys.exit(3)"], timeout_s=60)))', log)
    expect(code == 3, f'watch_process returned {code}')


@promise('0.1.0', 'the console explains itself')
def console(lib):
    pairs = {(r['verb'], r['resource']) for r in lib.data('api-resources')}
    known = {('get', 'devices'), ('describe', 'device'), ('scan', 'devices'), ('get', 'usage'), ('get', 'capability'), ('run', 'benchmark'), ('get', 'runs'),
             ('get', 'health'), ('logs', 'run'), ('get', 'config'), ('set', 'backend-python'), ('set', 'python-search')}
    expect(known <= pairs, 'commands that are gone', sorted(known - pairs))
    for resource in ('devices', 'usage', 'benchmark', 'runs', 'health', 'config', 'capability'): expect(lib.data('explain', resource)['fields'], resource)
    code, out, err, _ = lib.run('get', 'devices'); expect(code == 0 and out.startswith('ID') and 'cpu.0' in out, out, err)
    lib.refuses('get', 'nope', says='nope'); lib.refuses('get', 'devices', 'nope', says='nope')


@promise('0.1.0', 'the configuration is written only by set')
def configuration(lib):
    folder = lib.new('environments'); folder.mkdir(); file = lib.work / 'config.json'; before = file.read_bytes() if file.exists() else None
    lib.data('get', 'config'); expect((file.read_bytes() if file.exists() else None) == before, 'get config wrote the file')
    try:
        lib.data('set', 'python-search', folder); d = lib.data('get', 'config'); lib.obeys(d, 'get config')
        expect(any(p.endswith(folder.name) for p in d['python_search']), d['python_search'])
    finally:
        if before is None: file.unlink(missing_ok=True)
        else: file.write_bytes(before)


@promise('0.1.0', 'run benchmark ai measures each chip and checks every number', heavy=True)
def ai(lib):
    d = lib.data('run', 'benchmark', 'ai', timeout=HEAVY_TIMEOUT_S); lib.obeys(d, 'run benchmark ai')
    answers_for_every_chip(d, chips_of('ai', lib.devices))


def chips_of(benchmark, devices):
    """the ids of the chips this benchmark must give a row to: an NPU has no video engine, and only a card has memory of its own"""
    about = {'video': lambda d: d['type'] != 'npu', 'vram': lambda d: d['type'] == 'gpu' and not d['shared_memory'] and d['memory_mb']}
    return [d['id'] for d in devices if d['type'] in CHIP_TYPES and about.get(benchmark, lambda d: True)(d)]


def lacking(row, tests):
    """True when what the row says is missing is of the machine, not of the library: a runtime for the chip, free memory, a module, or
    every encoder of its video engine in the installed ffmpeg"""
    problem = row.get('problem') or ''
    return bool(problem) and (not row.get('backend') or any(x in problem for x in MACHINE_LACKS)
                              or 0 < len(tests) == (row.get('check') or '').count(NO_ENCODER))


def answers_for_every_chip(d, wanted):
    """every chip wanted has at least one result that passed its check, in the runtime its row counts. A chip that gave none fails, even
    with a reason; one that this machine has no way to measure makes the check a SKIP that names it, and is never a silent pass"""
    rows = {r['device']: r for r in d['devices']}; failed, unsupported = [f'{i}: not in the answer' for i in wanted if i not in rows], []
    for i, row in rows.items():
        tests = [t for t in d['tests'] if t['device'] == i and t['backend'] == row.get('backend')]
        if any(t['checked'] for t in tests): continue
        why = '; '.join(row[k] for k in ('problem', 'check', 'hint') if row.get(k)) or 'no result and no reason'
        (unsupported if lacking(row, tests) else failed).append(f'{i}: {why}')
    expect(not failed, 'chips that gave no result', *failed)
    if unsupported: raise Skip(' | '.join(['chips this machine cannot measure', *unsupported]))


# ---------------- 0.2.0 ----------------

@promise('0.2.0', '--version, --help, --option=value and unknown options')
def options(lib):
    for args in (('--version',), ('--help',), ('get', 'devices', '--help')): expect(lib.run(*args)[0] == 0, args)
    target = lib.new('inventory.json'); lib.data('scan', 'devices', f'--file={target}'); expect(target.is_file(), '--file=<file> did not write it')
    lib.refuses('get', 'devices', '--nope', '1', says='nope')


@promise('0.2.0', 'the commands hw-ai-probe and hw, with Tab completion')
def both_names(lib):
    for shell in ('bash', 'powershell'):
        out = lib.run('completion', shell)[1]; expect('hw-ai-probe' in out and re.search(r'\bhw\b(?!-)', out), shell)
    folder = pathlib.Path(lib.api('import sysconfig\nprint(json.dumps(sysconfig.get_path("scripts")))')); suffix = '.exe' if os.name == 'nt' else ''
    if not (folder / f'hw{suffix}').exists(): raise Skip('the commands are not in the scripts folder of this Python')
    for name in ('hw-ai-probe', 'hw'): expect(lib.version in lib.process([str(folder / (name + suffix)), 'version'])[1], name)


# ---------------- 0.3.0 ----------------

@promise('0.3.0', 'get skill shows the agent skill and writes it where told')
def skill(lib):
    d = lib.data('get', 'skill'); target = lib.new('skill') / 'SKILL.md'; lib.data('get', 'skill', '--file', target)
    expect(d['name'] == 'hw-ai-probe' and d['content'] and target.read_text(encoding='utf-8').strip() == d['content'].strip(), 'the file is not the skill shown')


@promise('0.3.0', 'the redirected output is UTF-8 and its JSON is ASCII')
def encoding(lib):
    lib.run('explain', 'devices')[3].decode('utf-8'); expect(lib.run('explain', 'devices')[0] == 0)
    expect(lib.run('get', 'devices', '-o', 'json')[3].isascii(), 'the JSON is not ASCII')


@promise('0.3.0', '"checks passed 10/12" is not a timeout')
def error_class(lib): expect(lib.api('from hw_ai_probe import sentinel\nprint(json.dumps(sentinel.classify("checks passed 10/12")))') != 'timeout')


# ---------------- 0.4.0 ----------------

@promise('0.4.0', 'what used to answer nothing is now an error with a hint')
def refusals(lib):
    log = lib.new('runs.jsonl'); write_log(lib, log); missing = lib.new('missing.jsonl')
    for args in (('get', 'runs', 'nope', '--log', log), ('get', 'usage', 'gpu.99'), ('get', 'runs', '--log', missing), ('get', 'health', '--log', missing), ('logs', 'run', 'good', '--log', missing),
                 ('describe', 'device', 'cpu.0', 'cpu.0'), ('run', 'benchmark', 'memory', 'cpu.0'), ('run', 'benchmark', 'memory', '--seconds', '3'), ('run', 'benchmark', 'memory', '--size-mb', '-5'),
                 ('run', 'benchmark', 'memory', '--size-mb', '99999999'), ('run', 'benchmark', 'ai', '--backend', 'nope'), ('set', 'backend-python', 'nope', lib.python)): lib.refuses(*args)
    expect(lib.run('get', 'devices', '--', 'ls')[0] == 2, 'a command after -- was dropped')


@promise('0.4.0', 'run benchmark disk creates the folder; --file writes the result')
def files(lib):
    folder, target = lib.new('new') / 'folder', lib.new('result.json')
    d = lib.data('run', 'benchmark', 'disk', '--size-mb', SMALL_SIZE_MB, '--folder', folder, '--file', target); raw = target.read_bytes()
    expect(folder.is_dir() and json.loads(raw) == d, 'the file is not the result shown'); expect(b'\r' not in raw, 'the lines do not end with LF')


@promise('0.4.0', 'dates in the measurements file carry seconds')
def dates(lib):
    d = lib.api('from hw_ai_probe import measurements as m\nd = m.load(sys.argv[1])\n'
                'm.register(d, "task", "cpu.0", {"value": 1.5, "unit": "s", "quality": None, "checked": True, "measured_at": m.now(), "source": "smoke"})\n'
                'm.write(sys.argv[1], d)\nprint(json.dumps(m.load(sys.argv[1])))', lib.new('measurements.json'))
    lib.obeys(d, 'measurements file'); row = d['tasks']['task']['cpu.0']
    expect(all(re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', t) for t in (d['updated_at'], row['measured_at'])) and row['value'] == 1.5, d)


# ---------------- 0.5.0 ----------------

PROGRAM = '''import os, sys, time
mode, answer = sys.argv[1:3]
if mode == 'fail': print('CUDA out of memory'); sys.exit(3)
if mode == 'slow': time.sleep(60)
time.sleep(1)
with open(os.environ['HW_AI_PROBE_WORK_TIME_FILE'], 'w') as f: f.write('0.5')
with open(answer, 'w') as f: f.write('the quick  brown fox' if mode == 'right' else 'something else')
'''


@promise('0.5.0', 'run benchmark custom runs a program and checks its answer')
def custom(lib):
    program, right = lib.new('program.py'), lib.new('expected.txt'); program.write_text(PROGRAM, encoding='utf-8'); right.write_text('The quick brown fox.', encoding='utf-8')
    def run(mode, *more, compare='words'):
        return lib.data('run', 'benchmark', 'custom', 'cpu.0', '--expected', right, '--answer', lib.new('answer.txt'), '--compare', compare, *more, '--', lib.python, program, mode, '{answer}')
    d = run('right'); lib.obeys(d, 'run benchmark custom')
    expect(d['status'] == 'ok' and d['checked'] is True and d['result']['similarity_pct'] == 100, 'a right answer', d)
    expect(d['result']['reported_work_s'] == 0.5 and d['result']['run_s'] >= 1, 'the time of the work', d['result'])
    expect(run('right', compare='exact')['checked'] is False, 'exact accepted another spacing'); expect(run('wrong')['checked'] is False, 'a wrong answer passed')
    d = run('fail'); expect((d['status'], d['exit_code'], d['error_class'], d['checked']) == ('error', 3, 'out_of_memory', False), 'a program that fails', d)
    d = run('slow', '--timeout-s', '2'); expect(d['error_class'] == 'timeout' and d['result']['run_s'] < 30, 'the time limit', d)
    lib.refuses('run', 'benchmark', 'custom', '--expected', right, '--', 'program-that-does-not-exist')


@promise('0.5.0', 'screen_state in every benchmark')
def screen(lib):
    d = lib.data('run', 'benchmark', 'memory', '--size-mb', SMALL_SIZE_MB); expect(d.get('screen_state', 'absent') in SCREEN_STATES, d)


@promise('0.5.0', 'usage.sample reads the usage with an inventory already collected')
def sample(lib):
    rows = lib.api('from hw_ai_probe import usage\nfrom hw_ai_probe.inventory import collect\nprint(json.dumps(usage.sample(collect())))')
    lib.obeys(rows, 'get usage'); expect({'memory', 'cpu.0'} <= {r['device'] for r in rows}, rows)


@promise('0.5.0', 'concurrency, vram, image and video are there and refuse a wrong option')
def chip_benchmarks(lib):
    hint = lib.data('run', 'benchmark', 'nope', code=2)['hint']; expect(all(b in hint for b in (*CHIP_BENCHMARKS, 'custom')), hint)
    fields = lib.data('explain', 'benchmark')['fields']; wanted = {'useful_copy_count', 'usable_memory_mb', 'image_fps', 'encode_fps', 'similarity_pct', 'screen_state'}
    expect(wanted <= fields.keys(), 'not explained', sorted(wanted - fields.keys()))
    for args in (('concurrency', '--copies', '0'), ('concurrency', '--backend', 'nope'), ('vram', 'gpu.99'), ('image', '--seconds', 'x'), ('video',)): lib.refuses('run', 'benchmark', *args)


@promise('0.5.0', 'get usage tells what the system can still promise, not only the free RAM')
def commit(lib):
    rows = {r['device']: r for r in lib.data('get', 'usage')}; free, limit = rows['memory']['commit_available_mb'], rows['memory']['commit_limit_mb']
    expect(rows['cpu.0']['commit_available_mb'] is None and (free is None) == (limit is None) and (limit is None or 0 <= free <= limit), rows['memory'])
    expect(os.name != 'nt' or limit, 'Windows always has a limit', rows['memory'])
    m = lib.api('from hw_ai_probe import usage\nm = usage.system_memory()\nprint(json.dumps([m, usage.free_for_programs_mb(m)]))')
    lib.obeys(m[0], 'python: usage.system_memory()'); expect(m[1] == min(v for k, v in m[0].items() if k.endswith('available_mb') and v is not None), m)


@promise('0.5.0', 'get processes shows the programs that hold the most memory')
def programs(lib):
    if platform.system() not in ('Windows', 'Linux'): raise Skip('read only on Windows and Linux')
    rows = lib.data('get', 'processes', '--limit', '5'); lib.obeys(rows, 'get processes')      # the summary is pasted in public: no name of a program in it
    held = [r['commit_used_mb'] if os.name == 'nt' else r['memory_used_mb'] for r in rows]
    expect(0 < len(rows) <= 5 and None not in held and held == sorted(held, reverse=True), 'not the biggest first', held)
    expect([r['pid'] for r in lib.data('get', 'processes', rows[0]['pid'])] == [rows[0]['pid']], 'the pid asked for did not come alone')
    lib.refuses('get', 'processes', 'nope', says='nope'); lib.refuses('get', 'processes', '--limit', '0')


def heavy_benchmark(lib, name, *more):
    d = lib.data('run', 'benchmark', name, *more, timeout=HEAVY_TIMEOUT_S); lib.obeys(d, f'run benchmark {name}')
    expect(d['screen_state'] in SCREEN_STATES, d['screen_state']); answers_for_every_chip(d, chips_of(name, lib.devices))


@promise('0.5.0', 'run benchmark concurrency', heavy=True)
def concurrency(lib): heavy_benchmark(lib, 'concurrency', '--copies', '2')


@promise('0.5.0', 'run benchmark vram', heavy=True)
def vram(lib):
    if not chips_of('vram', lib.devices): raise Skip('no card with memory of its own')
    heavy_benchmark(lib, 'vram')


@promise('0.5.0', 'run benchmark image', heavy=True)
def image(lib): heavy_benchmark(lib, 'image')


@promise('0.5.0', 'run benchmark video', heavy=True)
def video(lib):
    folder = lib.new('video')
    try: heavy_benchmark(lib, 'video', '--folder', folder)
    except AssertionError as e:
        if 'ffmpeg' in str(e) and '"error"' in str(e): raise Skip('no ffmpeg in the PATH') from None
        raise
    expect(not any(folder.iterdir()), 'the video benchmark left files behind')


def under_load(lib, chip, look, *more):
    """calls look() again and again while a synthetic job runs on the chip; False when the job did not run there"""
    command = [lib.python, '-m', 'hw_ai_probe', 'run', 'benchmark', 'concurrency', chip, *more, '--copies', '1', '--seconds', str(LOAD_S), '-o', 'json']
    load = subprocess.Popen(command, cwd=lib.work, env=lib.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while load.poll() is None: look()
        out = load.communicate()[0]
    except BaseException: end_tree(load); raise                         # the job would go on, keeping the chip busy and the folder in use
    try: return bool(json.loads(out)['devices'][0]['checked'])
    except (ValueError, KeyError, IndexError): return False


@promise('0.5.0', 'get usage shows the CUDA work of a card', heavy=True)
def cuda_usage(lib):
    card = next((d['id'] for d in lib.devices if any(b['name'] == 'cuda' for b in d['backends'])), None)
    if not card: raise Skip('no card with CUDA')
    seen = []
    if not under_load(lib, card, lambda: seen.append(lib.data('get', 'usage', card)[0]['utilization_pct']), '--backend', 'cuda'):
        raise Skip('no Python with PyTorch and CUDA measured the card (pass --config)')
    known = [u for u in seen if u is not None]
    if not known: raise Skip(f'nothing on this machine tells the usage of {card}')             # a virtual or a partitioned card
    expect(max(known) >= BUSY_PCT, f'{card} was at most {max(known)}% busy under a full CUDA load')


# ---------------- 0.6.0 ----------------

@promise('0.6.0', 'the processor is listed once, with a name')
def processor(lib):
    cpus = [d for d in lib.devices if d['type'] == 'cpu']
    if not cpus[0]['identified']: raise Skip('the system does not say what the processor is')
    expect(len(cpus) == 1 and cpus[0]['name'] and cpus[0]['name'] != 'unknown CPU', [(d['id'], d['name']) for d in cpus])
    expect(next(r['name'] for r in lib.data('get', 'usage') if r['device'] == 'cpu.0') == cpus[0]['name'], 'get usage gives it another name')


@promise('0.6.0', 'the usage data of the AI runtimes is turned off, and a choice of the user is kept')
def quiet_runtimes(lib):
    code = ('import os\nfrom hw_ai_probe.inventory import collect\nnames = ["OPENVINO_TELEMETRY_OPTOUT", "ORT_DISABLE_TELEMETRY"]\n'
            'for n in names: os.environ.pop(n, None)\nif len(sys.argv) > 1: os.environ[names[1]] = sys.argv[1]\n'
            'collect(); print(json.dumps([os.environ.get(n) for n in names]))')
    expect(lib.api(code) == ['1', '1'], 'still on'); expect(lib.api(code, '0') == ['1', '0'], 'the value already set was changed')


@promise('0.6.0', 'ai.declared needs only the inventory')
def declared_alone(lib):
    alone, given = lib.api('from hw_ai_probe import ai\nfrom hw_ai_probe.inventory import collect, common\ninv = collect()\n'
                           'print(json.dumps([ai.declared(inv), ai.declared(inv, ctx=common.Ctx())]))')
    lib.obeys(alone, 'get capability'); expect(alone == given, 'not what it says with a ctx', alone, given)


@promise('0.6.0', 'the declared capability is the same in every reading')
def declared_steady(lib):
    first, second = lib.data('get', 'capability'), lib.data('get', 'capability'); expect(first == second, first, second)


@promise('0.6.0', 'ai.measure needs only the inventory', heavy=True)
def measure_alone(lib):
    d = lib.api('from hw_ai_probe import ai\nfrom hw_ai_probe.inventory import collect\nprint(json.dumps(ai.measure(collect(), devices=["cpu.0"], seconds=0.2)))',
                timeout=HEAVY_TIMEOUT_S)
    lib.obeys(d, 'run benchmark ai'); answers_for_every_chip(d, ['cpu.0'])


@promise('0.6.0', 'the memory peak of a watched run')
def run_memory_peak(lib):
    log = lib.new('memory.jsonl')
    code = lib.api('from hw_ai_probe import run_memory, sentinel\n'
                   'child = "import time; y = b\'x\' * (150 << 20); time.sleep(1)"\n'
                   'print(json.dumps(sentinel.watch_process(sys.argv[1], "big", [sys.executable, "-c", child], timeout_s=60, '
                   'memory=run_memory.watcher({"devices": []}))))', log)
    rows = lib.data('get', 'runs', '--log', log); lib.obeys(rows, 'get runs')
    peak = rows[0].get('process_memory_mb')
    expect(code == 0 and (sys.platform == 'darwin' or (peak or 0) >= 150), rows)


@promise('0.6.0', 'a benchmark in a process of its own answers, refuses a wrong option and stops at its limit')
def benchmark_apart(lib):
    r, wrong, late = lib.api('from hw_ai_probe import benchmark_process as b\nfrom hw_ai_probe.console import Error\n'
                             'def call(*a, **k):\n    try: return b.run(*a, warn=lambda w: None, **k)\n    except Error as e: return [e.message, e.hint]\n'
                             'print(json.dumps([call("memory", options={"size_mb": 8}, timeout_s=120), call("memory", options={"copies": 2}), '
                             'call("memory", timeout_s=0.01)]))')
    lib.obeys(r, 'run benchmark memory'); expect(r['checked'] is True, r)
    expect('--copies' in wrong[0] and wrong[1], wrong); expect('0.01 s' in late[0] and late[1], late)


@promise('0.6.0', 'a benchmark removes the old temporary folder of a program that ended, and no other')
def leftovers(lib):
    root = lib.new('temporary'); root.mkdir()
    old, recent, alive, left = lib.api('import os, subprocess, tempfile\nfrom hw_ai_probe import benchmark_process\n'
                                       'p = subprocess.Popen([sys.executable, "-c", ""]); p.wait(); tempfile.tempdir = root = sys.argv[1]\n'
                                       'names = [f"hw-ai-probe-{p.pid}-old", f"hw-ai-probe-{p.pid}-recent", f"hw-ai-probe-{os.getpid()}-old"]\n'
                                       'for n in names: os.mkdir(os.path.join(root, n))\n'
                                       'for n in names[::2]: os.utime(os.path.join(root, n), (1, 1))\n'
                                       'benchmark_process.run("memory", options={"size_mb": 8}, warn=lambda w: None, timeout_s=120)\n'
                                       'print(json.dumps([*names, os.listdir(root)]))', root)
    expect(sorted(left) == sorted([recent, alive]), 'left', left, 'had', [old, recent, alive])


@promise('0.6.0', 'run benchmark vram does not fill a card when the system has little memory left to promise')
def vram_with_little_commit(lib):
    free = lib.api('from hw_ai_probe import usage\nprint(json.dumps([usage.commit_available_mb(), usage.system_memory()["commit_available_mb"]]))')
    expect((free[0] is None) == (free[1] is None), 'usage.commit_available_mb', free)
    if not chips_of('vram', lib.devices): raise Skip('no card with memory of its own')
    rows = lib.api('from hw_ai_probe import vram\nfrom hw_ai_probe.inventory import collect, common\n'
                   'print(json.dumps(vram.measure(collect(), common.Ctx(), commit_mb=lambda: 1)["devices"]))')
    ready = [r for r in rows if r['backend']]                         # a runtime was found: only the commit keeps it from starting
    if not ready: raise Skip(f'no runtime to fill the card: {rows[0]["problem"]}')
    expect(all('not enough free commit' in (r['problem'] or '') and r['hint'] and r['usable_memory_mb'] is None for r in ready), ready)


@promise('0.6.0', 'OpenVINO measures a card made for another runtime only when asked, and says so', heavy=True)
def runtime_of_others(lib):
    card = next((d['id'] for d in lib.devices if d['type'] == 'gpu' and (names := {b['name'] for b in d['backends']}) & {'cuda', 'rocm'} and 'openvino' in names), None)
    if not card: raise Skip('no card of another runtime that OpenVINO lists too')
    d = lib.data('run', 'benchmark', 'image', card, '--seconds', '1', timeout=HEAVY_TIMEOUT_S)
    expect(all(t['backend'] != 'openvino' for t in d['tests']), 'measured without being asked', d['tests'])
    d = lib.data('run', 'benchmark', 'ai', card, '--seconds', '1', timeout=HEAVY_TIMEOUT_S)
    expect(all(t['backend'] != 'openvino' for t in d['tests']), 'measured without being asked', d['tests'])
    row = lib.data('run', 'benchmark', 'image', card, '--backend', 'openvino', '--seconds', '1', timeout=HEAVY_TIMEOUT_S)['devices'][0]
    if row['problem']: raise Skip(f'{card} was not measured by OpenVINO: {row["problem"]}')
    expect('do not represent it' in (row['hint'] or ''), 'no warning', row)


# ---------------- 0.7.0 ----------------

@promise('0.7.0', 'each process in a card says which card it is in')
def card_of_each_process(lib):
    bare, now = lib.api('from hw_ai_probe import gpu_usage\nfrom hw_ai_probe.inventory import collect\n'
                        'print(json.dumps([gpu_usage.read_now(), gpu_usage.read_now(collect())]))')
    for r in (bare, now): lib.obeys(r, 'python: gpu_usage.read_now()')
    expect(all(p['device'] is None for p in bare['processes']), 'a device without an inventory')       # no name of a program in the summary
    if not now['processes']: raise Skip('no process is computing on a card with CUDA')
    ids = {d['id'] for d in lib.devices if d['type'] == 'gpu'}; expect(all(p['device'] in ids for p in now['processes']), [p['device'] for p in now['processes']], sorted(ids))


@promise('0.7.0', 'get device-processes says which programs use each GPU and NPU')
def programs_of_each_chip(lib):
    code, out, err, _ = lib.run('get', 'device-processes', '-o', 'json')
    if code == 2: expect(json.loads(out)['hint'], 'an error without a hint'); raise Skip('this machine does not say which programs use its chips')
    rows = json.loads(out); lib.obeys(rows, 'get device-processes')                 # the summary is pasted in public: no name of a program in it
    ids = {d['id'] for d in lib.devices if d['type'] in ('gpu', 'npu')}
    expect(all(r['device'] in ids | {None} for r in rows), sorted({str(r['device']) for r in rows}), sorted(ids))
    expect(len({(r['device'], r['pid']) for r in rows if r['device']}) == sum(1 for r in rows if r['device']), 'a program comes twice in the same chip')
    lib.refuses('get', 'device-processes', 'cpu.0', says='cpu.0')


@promise('0.7.0', 'get device-processes shows the program that keeps each chip busy', heavy=True)
def program_at_work(lib):
    if sys.platform != 'win32': raise Skip('the usage of each program is read only on Windows')
    failed, idle, dark = [], [], []
    for d in lib.devices:
        if d['type'] not in ('gpu', 'npu'): continue
        there = {r['pid'] for r in lib.data('get', 'device-processes', d['id'])}; seen = []
        def look(): seen.extend(r['utilization_pct'] for r in lib.data('get', 'device-processes', d['id']) if r['pid'] not in there)
        if not under_load(lib, d['id'], look): idle.append(d['id']); continue
        unseen = any(b['name'] == 'cuda' for b in d['backends']) and None in seen            # a CUDA load that the counters do not see is unknown (ADR-0041)
        if unseen or any(seen): continue
        if d['type'] == 'gpu' and d['shared_memory'] and 0 in seen and screen_is_off(lib): dark.append(d['id']); continue       # Windows gives 0% there (docs/reference.md)
        failed.append(f'{d["id"]}: {len(seen)} readings of new programs, none with usage')
    expect(not failed, 'nobody seen at work in a busy chip', *failed)
    missing = [f'no job ran on {", ".join(idle)}'] * bool(idle) + [f'the screen is off, and Windows does not count the work of {", ".join(dark)}: turn it on'] * bool(dark)
    if missing: raise Skip('; '.join(missing))


def screen_is_off(lib): return lib.api('from hw_ai_probe import screen\nprint(json.dumps(screen.state()))') == 'off'


@promise('0.7.0', 'two chips never have the same index in a runtime')
def one_index_each(lib):
    where = [(b['name'], b.get('index', b.get('device'))) for d in lib.devices for b in d['backends']]; where = [w for w in where if w[1] is not None]
    if not where: raise Skip('no runtime lists a chip of this machine')
    expect(len(set(where)) == len(where), 'two chips with the same index', sorted(f'{name} {index}' for name, index in where))


@promise('0.7.0', 'the tool of each card and get devices agree on which card it is')
def address_of_each_card(lib):
    readings = lib.api('from hw_ai_probe import gpu_usage\nprint(json.dumps(gpu_usage.read_devices()))'); lib.obeys(readings, 'python: gpu_usage.read_devices()')
    tool = {(r['backend'], r['index']): r['pci_slot'] for r in readings if r['pci_slot']}
    pairs = [(d['id'], d['raw'].get('pci_slot'), tool[b['name'], b.get('index')]) for d in lib.devices for b in d['backends'] if (b['name'], b.get('index')) in tool]
    pairs = [p for p in pairs if p[1]]
    if not pairs: raise Skip('no card whose own tool tells its PCI address')
    expect(all(ours == theirs for _, ours, theirs in pairs), 'the inventory and the tool of the card give different addresses', pairs)


# ---------------- 0.8.0 ----------------

@promise('0.8.0', 'run smoke-test tells a failure by its exit code and leaves nothing behind')
def smoke_test_command(lib):
    expect(('run', 'smoke-test') in {(r['verb'], r['resource']) for r in lib.data('api-resources')}, 'the command is not there')
    lib.refuses('run', 'smoke-test', 'gpu.0', says='gpu.0'); lib.refuses('run', 'smoke-test', '--heavy', 'yes', says='--heavy')
    # with three checks of its own instead of all of them, which would run this one again without end
    code, result, left = lib.api('import contextlib, io, os, tempfile\nfrom hw_ai_probe import __main__, smoke\ntempfile.tempdir = root = tempfile.mkdtemp()\n'
                                 'def good(lib): pass\ndef broken(lib): raise AssertionError("broken")\ndef absent(lib): raise smoke.Skip("absent")\n'
                                 'smoke.PROMISES[:] = [("0.1.0", f.__name__, f, False) for f in (good, broken, absent)]\n'
                                 'with contextlib.redirect_stdout(io.StringIO()) as out: code = __main__.main(["run", "smoke-test", "-o", "json"])\n'
                                 'print(json.dumps([code, json.loads(out.getvalue()), os.listdir(root)]))')
    lib.obeys(result, 'run smoke-test')
    expect(code == 1 and [c['status'] for c in result['checks']] == ['PASS', 'FAIL', 'SKIP'], f'exit code {code}', result['checks'])
    expect(not left, 'left behind', left)


# ---------------- what changed since another version ----------------

def differences(old, new, where):
    """the paths where two values differ; numbers that vary by themselves are not compared, only that they are there"""
    if isinstance(old, dict) and isinstance(new, dict):
        gone, came = [f'{where}.{k}: gone' for k in old if k not in new], [f'{where}.{k}: new' for k in new if k not in old]
        return gone + came + [d for k in old if k in new for d in differences(old[k], new[k], f'{where}.{k}')]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, f'{where}[{i}]')]
    return [] if old == new else [f'{where}: {shown(old)} -> {shown(new)}']


def shown(value): text = json.dumps(value, ensure_ascii=False); return text if len(text) <= 80 else text[:77] + '...'


def changes(old, new):
    """what differs between two installed versions, to be read next to the CHANGELOG. A number that moves between two readings of the
    same version (usage) is not a change, so of get usage only the fields are compared; the wording of explain is not compared either"""
    out = []
    for args in (('get', 'devices'), ('get', 'capability'), ('api-resources',)):
        out += differences(old.data(*args), new.data(*args), ' '.join(args))
    a, b = ({r['device']: sorted(r) for r in lib.data('get', 'usage')} for lib in (old, new)); out += differences(a, b, 'get usage')
    a, b = (lib.api('from hw_ai_probe import contract\nprint(json.dumps(contract.load()))') for lib in (old, new)); a.pop('about', None); b.pop('about', None)
    return out + differences(a, b, 'contract')


# ---------------- the run ----------------

def cleaner(*folders):
    """removes from a text what identifies the person or the machine, so that the summary can be pasted anywhere"""
    try: user = getpass.getuser()
    except (OSError, KeyError, ImportError): user = ''                  # a container that runs as a number without a name
    names = [(str(f), '<folder>') for f in folders] + [(os.path.expanduser('~'), '~'), (platform.node(), '<host>'), (user, '<user>')]
    def clean(text):
        for name, instead in names:
            for form in {name, name.replace('\\', '\\\\'), name.replace('\\', '/')}:
                if len(form) > 2: text = re.sub(rf'(?<!\w){re.escape(form)}(?!\w)', lambda _: instead, text, flags=re.IGNORECASE)
        return text
    return clean


def judge(function, lib):
    """(status, detail) of a check"""
    try: function(lib); return 'PASS', ''
    except Skip as e: return 'SKIP', str(e)
    except AssertionError as e: return 'FAIL', str(e) or 'the check failed'
    except Exception as e: return 'FAIL', f'{type(e).__name__}: {e}'              # a command that hangs, a field that is gone…


def run(python=sys.executable, expected=None, heavy=False, config=None, baseline=None, show=lambda result, position, total: None):
    """tests the library installed in this Python and gives the result, with nothing in it that identifies the person or the machine: the
    'run smoke-test' of the contract, plus what 'changed' when there is a baseline. show gets each check when it ends. The temporary folder
    goes at the end, whatever happens; what something still holds is told in 'hint'. NotInstalled when there is nothing to test"""
    start = time.time(); results = []; hint = changed = None
    with tempfile.TemporaryDirectory(prefix='hw-ai-probe-smoke-', ignore_cleanup_errors=True) as work:
        work = os.path.realpath(work); clean = cleaner(work, os.path.dirname(os.path.abspath(python))); lib = Library(python, os.path.join(work, 'new'), config)
        try: version = lib.version
        except (AssertionError, OSError) as e: raise NotInstalled(clean(str(e)).strip()) from None
        due = [(since, text, f) for since, text, f, slow in PROMISES if number(since) <= number(expected or version) and (heavy or not slow)]
        if expected: due.insert(0, (expected, 'this is the version installed', lambda lib: expect(lib.version == expected, f'found {lib.version}')))
        for since, text, function in due:
            status, detail = judge(function, lib); results.append({'since': since, 'check': text, 'status': status, 'detail': clean(detail) or None}); show(results[-1], len(results), len(due))
        try: files = lib.files
        except Exception: files = []                                    # noqa: BLE001 — a library that hangs or crashes here already failed above
        own = [[name, disk] for name, _, disk in files if name.startswith(PACKAGE)]
        if baseline: old = Library(baseline, os.path.join(work, 'old'), config); changed = {'since': old.version, 'differences': [clean(c) for c in changes(old, lib)]}
        try: chips = [{'device': d['id'], 'name': clean(d['name'] or '') or None} for d in lib.devices]
        except Exception: chips = []                                    # noqa: BLE001 — the same
    if os.path.lexists(work): hint = cleaner()(f'something still holds a temporary folder, remove it by hand: {work}')
    count = {s: sum(r['status'] == s for r in results) for s in ('PASS', 'FAIL', 'SKIP')}
    return {'version': version, 'fingerprint': fingerprint(own) if own else None, 'file_count': len(files), 'intact_file_count': sum(sha == disk for _, sha, disk in files),
            'system': f'{platform.system()} {platform.release()} {platform.machine()}', 'python_version': platform.python_version(), 'devices': chips, 'heavy': heavy,
            'passed_count': count['PASS'], 'failed_count': count['FAIL'], 'skipped_count': count['SKIP'], 'elapsed_s': round(time.time() - start), 'hint': hint,
            'checks': results, **({'changed': changed} if changed else {})}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--python', default=sys.executable, help='the Python that has hw-ai-probe installed (default: this one)')
    p.add_argument('--expect', help='the version that must be installed; its promises are the ones checked')
    p.add_argument('--heavy', action='store_true', help='also every benchmark on every chip')
    p.add_argument('--config', help='a hw-ai-probe config.json to copy, so that the heavy benchmarks find your runtimes (never changed)')
    p.add_argument('--baseline', help='the Python of another version, to list what changed since it')
    p.add_argument('--file', help='write the result here as JSON too')
    o = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr): stream.reconfigure(encoding='utf-8', errors='replace')     # redirected on Windows, it would be cp1252
    def leave(number, frame): raise SystemExit(128 + number)             # through the finally blocks, which end the programs and remove the folder
    for name in ('SIGTERM', 'SIGHUP', 'SIGBREAK'):
        if hasattr(signal, name): signal.signal(getattr(signal, name), leave)
    def show(r, position, total): print(f'{r["status"]}  {r["since"]}  {r["check"]}' + (f'\n      {r["detail"][:DETAIL_SIZE]}' if r['detail'] else ''), flush=True)
    try: d = run(o.python, o.expect, o.heavy, o.config, o.baseline, show)
    except NotInstalled as e:
        print(f'error: no hw-ai-probe in this Python\n  {e}\n  hint: install it there (pip install hw-ai-probe) or pass --python <python>', file=sys.stderr); return 2
    if 'changed' in d:
        print(f'\nChanged since {d["changed"]["since"]} (each line should be explained by the CHANGELOG):'); print('\n'.join(f'  {c}' for c in d['changed']['differences']) or '  nothing')
    summary = {'version': d['version'], 'package_files': f'{d["intact_file_count"]} of {d["file_count"]} match the sha256 of the package',
               'fingerprint': d['fingerprint'] or 'none (installed from a source folder)', 'system': d['system'], 'python': d['python_version'],
               'chips': ', '.join(f'{c["device"]} {c["name"]}' for c in d['devices']) or 'unknown', 'heavy': d['heavy'],
               'passed': d['passed_count'], 'failed': d['failed_count'], 'skipped': d['skipped_count'], 'elapsed_s': d['elapsed_s'], **({'hint': d['hint']} if d['hint'] else {})}
    print('\n----- hw-ai-probe smoke test summary -----'); print('\n'.join(f'{k}: {v}' for k, v in summary.items()))
    for r in d['checks']:
        if r['status'] != 'PASS': print(f'{r["status"]} ({r["since"]}) {r["check"]}: {r["detail"][:DETAIL_SIZE]}')
    if o.file: pathlib.Path(o.file).write_text(json.dumps(d, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return 1 if d['failed_count'] else 0


if __name__ == '__main__': sys.exit(main())
