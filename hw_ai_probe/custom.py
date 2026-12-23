"""The benchmark of a program given by the caller, such as one that runs a real AI model: it runs the command, measures it and
compares its answer with the expected one. It knows no task and no model: the program, the input and the expected answer come from the
caller, and so does the chip, which the program is told and is responsible for using (ADR-0030).

  measure(inventory, ['python', 'transcribe.py'], 'expected.txt', device='gpu.1', input='audio.wav', compare='words', min_similarity_pct=90)

What the command may have in its arguments, replaced before it runs: {input} (without it, the input goes at the end), {answer} (the file
where the program writes its answer; without one, the answer is what it prints on stdout), {device} (gpu.1) and the name of a
backend, {cuda} or {openvino}: the name of the chip in that runtime (0, GPU.1). The program also gets HW_AI_PROBE_DEVICE and
HW_AI_PROBE_DEVICE_<BACKEND> in its environment, and HW_AI_PROBE_WORK_TIME_FILE: a file where it may write, in seconds, how long the work
took without the loading. A wrong call raises Error before anything runs; a program that fails is a result."""
import contextlib, math, os, re, subprocess, tempfile, threading, time

from hw_ai_probe import compare as _compare, power, processes, screen, sentinel
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import backends as _backends, common

DEFAULT_TIMEOUT_S = 600.0
MAX_TIMEOUT_S = 2_000_000       # 23 days: the system waits take a number of milliseconds in 31 bits
CHECKER = 'checker'             # the compare of the result when a program of the caller compared
MEMORY_EVERY_S = 0.25           # the RAM of the program is read this often
USAGE_EVERY_S = 1.0             # the usage of the devices is read this often (one reading takes up to half a second)
SENSOR_WAIT_S = 5.0             # past this, a stuck reading is left behind when the program ends
END_WAIT_S = 5.0                # after the tree is ended, how long to wait for the rest of its output
DEVICE_VARIABLE = 'HW_AI_PROBE_DEVICE'
WORK_TIME_VARIABLE = 'HW_AI_PROBE_WORK_TIME_FILE'
PEAKS = {'peak_utilization_pct': 'utilization_pct', 'peak_memory_used_mb': 'memory_used_mb', 'peak_shared_memory_used_mb': 'shared_memory_used_mb',
         'peak_temperature_c': 'temperature_c', 'peak_clock_mhz': 'clock_mhz', 'pcie_generation': 'pcie_generation', 'pcie_lane_count': 'pcie_lane_count'}
BEFORE = {'memory_used_before_mb': 'memory_used_mb', 'shared_memory_used_before_mb': 'shared_memory_used_mb'}
HINTS = {'timeout': 'give it more time (--timeout-s <seconds>), or run the command by itself to see where it stops',
         'out_of_memory': 'free the memory of the chip and the RAM (hw-ai-probe get usage shows both), or run a smaller job',
         'missing_file': 'check the paths in the command: it runs in the current folder'}
OTHER_HINT = 'run the command by itself to see its whole output'


def _usage(inventory, device=None):
    from hw_ai_probe import usage
    return usage.sample(inventory, device)


# ---------------- the call: checked before anything runs ----------------
def _command(command, name):
    if isinstance(command, (list, tuple)) and command and all(isinstance(x, (str, os.PathLike)) for x in command): return [os.fspath(x) for x in command]
    raise Error(f'missing command: the {name} to run', "a list with the program and its arguments: ['python', 'program.py'] (command line: after --)"
                if name == 'program' else "a list with the program and its arguments: ['python', 'compare.py'] (command line: --checker \"python compare.py\")")


def _existing(path, option):
    if path and os.path.isfile(path): return os.path.abspath(path)
    raise Error(f'{option} file not found: {path}' if path else f'missing {option} file', f'pass a file that exists: --{option} <file>')


def _number_in(value, low_open, high, name, hint):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and low_open < value <= high
    if not ok: raise Error(f'invalid {name}: {value}', hint)
    return value


def same_file(a, b):
    """do the two paths lead to the same file (one that does not exist yet included)?"""
    try: return os.path.samefile(a, b)
    except OSError: return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _chip(inventory, device):
    if device is None: return None
    chip = next((d for d in inventory.get('devices') or [] if d['id'] == device), None)
    if chip is None: raise Error(f'unknown device: {device}', 'list the ids with: hw-ai-probe get devices')
    return chip


def _names_of(chip):
    """{backend: the name of the chip in that runtime, as text}: {'cuda': '0', 'openvino': 'GPU.1'}; the first one of each backend"""
    out = {}
    for b in (chip or {}).get('backends') or []:
        name = b.get('index', b.get('device'))
        if name is not None: out.setdefault(b['name'], str(name))
    return out


def _fill(command, values):
    """the command with each {name} of values replaced; any other text in braces (a JSON, a format) stays as it is"""
    return [re.sub(r'\{([a-z_]+)\}', lambda m: values.get(m.group(1), m.group(0)), x) for x in command]


def _uses(command, name): return any('{' + name + '}' in x for x in command)


def _filled(command, chip, input, answer):
    """the command ready to run; Error when it asks for something the call did not give"""
    names = _names_of(chip)
    for name, value, hint in (('input', input, 'say which file it is: --input <file>'), ('answer', answer, 'say where the program writes it: --answer <file>'),
                              ('device', chip, 'say which chip it is, e.g. run benchmark custom gpu.0')):
        if _uses(command, name) and not value: raise Error(f'the command has {{{name}}} and no {name} was given', hint)
    for backend, _ in _backends.discover():
        if _uses(command, backend) and backend not in names:
            raise Error(f"the command has {{{backend}}} and {chip['id']} has no {backend} backend" if chip else f'the command has {{{backend}}} and no device was given',
                        f"its backends: {', '.join(names) or 'none'}; hw-ai-probe describe device {chip['id']} says more" if chip
                        else 'say which chip it is, e.g. run benchmark custom gpu.0')
    values = {**names, **({'input': input} if input else {}), **({'answer': answer} if answer else {}), **({'device': chip['id']} if chip else {})}
    return _fill(command, values) + ([input] if input and not _uses(command, 'input') else [])


def _environment(chip, extra):
    """the environment of the program: that of this process, what the caller adds and the chip (one left from an outer run is dropped).
    A Python program prints UTF-8, which is how its answer is read (on Windows, a pipe would get the ANSI code page)"""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(DEVICE_VARIABLE)}
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    if chip: env.update({DEVICE_VARIABLE: chip['id'], **{f'{DEVICE_VARIABLE}_{b.upper()}': name for b, name in _names_of(chip).items()}})
    return {**env, **(extra or {})}


# ---------------- the run ----------------
@contextlib.contextmanager
def _sampled(read, every_s):
    """the list of what read() gave while the block ran, one reading at once and then every every_s; a reading that fails is skipped and
    one stuck past SENSOR_WAIT_S is left behind"""
    readings, result, stop = [], [], threading.Event()
    def loop():
        while True:
            try: x = read()
            except Exception: x = None                              # noqa: BLE001 — a sensor that fails never stops the program
            if x: readings.append(x)
            if stop.wait(every_s): return
    thread = threading.Thread(target=loop, daemon=True); thread.start()
    try: yield result
    finally: stop.set(); thread.join(SENSOR_WAIT_S); result.extend(list(readings))


def _stop(pid, since):
    """ends the program and its descendants, by PID: also the ones in a session of their own, and the ones left by a program that already ended (on
    Windows). since: when the program started (see processes.tree); a pid that now belongs to another process is left alone"""
    born = {p: sentinel.process_start(p) for p in processes.tree(pid, since=since) if p != pid}
    sentinel._end_tree(pid)
    for p, start in born.items():
        if start is not None and sentinel.process_alive(p, start): sentinel._end_tree(p)


def _run(command, timeout_s, cwd, env, watch=lambda pid, since: contextlib.nullcontext()):
    """runs the command to its end or to the time limit, which ends its whole tree: {stdout, stderr, exit_code (None past the limit), run_s}.
    watch(pid, since): a context that is open while the program runs; since: when it started"""
    since, t0 = time.time(), time.perf_counter()
    try:
        p = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             **({} if os.name == 'nt' else {'start_new_session': True}))
    except (OSError, ValueError) as e:
        raise Error(f'could not run {command[0]}: {getattr(e, "strerror", None) or e}', 'check that the program exists and can run; use its full path if it is not in the PATH') from None
    with watch(p.pid, since):
        try:
            out, err = p.communicate(timeout=timeout_s)
            return {'stdout': out, 'stderr': err, 'exit_code': p.returncode, 'run_s': time.perf_counter() - t0}
        except subprocess.TimeoutExpired:
            run_s = time.perf_counter() - t0
            _stop(p.pid, since)
            try: out, err = p.communicate(timeout=END_WAIT_S)
            except subprocess.TimeoutExpired as e: out, err = e.stdout or b'', e.stderr or b''       # something outside the tree holds the pipe
            return {'stdout': out, 'stderr': err, 'exit_code': None, 'run_s': run_s}
        except BaseException:                                       # Ctrl+C reaches only this process: the program is in its own session
            _stop(p.pid, since); p.wait(); raise


def _failure(done, timeout_s):
    """{status, exit_code, error_class, problem, hint} of a finished run"""
    code = done['exit_code']
    if code == 0: return {'status': 'ok', 'exit_code': 0, 'error_class': None, 'problem': None, 'hint': None}
    if code is None: code, klass, problem = sentinel.TIMEOUT_EXIT_CODE, 'timeout', f'passed {timeout_s:g} s; the program and its children were stopped'
    else:
        output = '\n'.join(x for x in (done[k].decode('utf-8', errors='replace').strip() for k in ('stdout', 'stderr')) if x)
        klass, problem = sentinel.explain_exit(code, '\n'.join(output.splitlines()[-sentinel.LINES_TO_CLASSIFY:]))
        if code < 0: code, problem = 128 - code, f'ended by signal {-code}; {problem}'               # as a shell gives it: 137 for signal 9
    return {'status': 'error', 'exit_code': code, 'error_class': klass, 'problem': problem, 'hint': HINTS.get(klass, OTHER_HINT)}


def _reported_work(path, run_s):
    """(the seconds of work the program wrote in the file, None) or (None, why they do not count); (None, None) when it wrote no file. The
    library cannot check that number, only that it fits in the time the program ran"""
    try:
        with open(path, encoding='utf-8-sig', errors='replace') as f: text = f.read().strip()
    except FileNotFoundError: return None, None
    except OSError as e: return None, f'the time written in {WORK_TIME_VARIABLE} could not be read: {e.strerror or e}'
    try: value = float(text)
    except ValueError: value = math.nan
    if 0 < value <= run_s: return round(value, 6), None
    return None, (f'the time written in {WORK_TIME_VARIABLE} does not count: {text[:_compare.EXCERPT_SIZE]!r} is not a number of seconds above 0 '
                  f'and up to the {run_s:.3f} s the program ran')


# ---------------- the answer ----------------
def _signature(path):
    """what changes when the file is written. The change time tells even a copy that keeps the date of its source; on Windows that field
    is the creation time, so there such a copy over an identical file looks unwritten"""
    try: s = os.stat(path); return s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino
    except OSError: return None


def _by_checker(checker, answer, expected, timeout_s, cwd, env):
    """(similarity, None) printed by the checker as its last line, or (None, why there is none)"""
    if not _uses(checker, 'answer') and not _uses(checker, 'expected'): checker = [*checker, '{answer}', '{expected}']
    try: done = _run(_fill(checker, {'answer': answer, 'expected': expected}), timeout_s, cwd, env)
    except Error as e: return None, f'the checker did not run: {e.message}'
    if done['exit_code'] != 0: return None, f"the checker failed: {_failure(done, timeout_s)['problem']}"
    lines = done['stdout'].decode('utf-8', errors='replace').split('\n')
    last = next((l.strip() for l in reversed(lines) if l.strip()), '')
    try: value = float(last)
    except ValueError: value = math.nan
    return (value, None) if 0 <= value <= 100 else (None, f'the checker must print a number from 0 to 100 as its last line, and printed {last[:_compare.EXCERPT_SIZE]!r}')


def _verdict(method, similarity, minimum, where):
    """(checked, check)"""
    if method == 'exact':
        return (True, 'sha256 of the answer equals sha256 of the expected one') if similarity == 100 else (False, f'mismatch: sha256 of the answer differs from the expected one ({where})')
    shown = f'{_shown(similarity):g}% ({method})'
    if similarity >= minimum: return True, f'the similarity to the expected answer is {shown}, and at least {minimum:g}% was asked for'
    return False, f'mismatch: the similarity to the expected answer is {shown}, under the {minimum:g}% asked for' + (f'; it first differs at: {where}' if where else '')


def _shown(similarity): return math.floor(round(similarity * 100, 6)) / 100         # rounded down: 99.999 is not a match, and 100.0 would say it is


# ---------------- the readings ----------------
def _numbers(rows, key):
    return [r[key] for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]


def _summary(before, readings):
    """one row per device: what was in use before and the highest reading of each measure while the program ran"""
    first, by_device = {r['device']: r for r in before}, {}
    for reading in readings:
        for r in reading: by_device.setdefault(r['device'], []).append(r)
    out = []
    for device, rows in by_device.items():
        utilization = _numbers(rows, 'utilization_pct')
        out.append({'device': device, 'name': rows[0].get('name'), 'memory_mb': rows[0].get('memory_mb'),
                    'mean_utilization_pct': round(sum(utilization) / len(utilization), 1) if utilization else None,
                    **{k: first.get(device, {}).get(source) for k, source in BEFORE.items()},
                    **{k: max(_numbers(rows, source), default=None) for k, source in PEAKS.items()}})
    return out


def _device_memory(before, readings, device):
    """how much more memory of the chip (its own plus the shared) was in use at the peak than before the program; None when not read"""
    def total(rows):
        values = [x for r in rows if r['device'] == device for x in (r.get('memory_used_mb'), r.get('shared_memory_used_mb')) if x is not None]
        return sum(values) if values else None
    start, during = total(before), [x for x in map(total, readings) if x is not None]
    return max(0, round(max(during) - start)) if start is not None and during else None


def _process_memory(readings):
    """the most RAM of the whole tree at one moment, or of a single process between two readings when that is more; None when not read"""
    return round(max(max(now, peak) for now, peak in readings)) if readings else None


def measure(inventory, command, expected, device=None, input=None, answer=None, compare=None, min_similarity_pct=None, checker=None,
            timeout_s=DEFAULT_TIMEOUT_S, cwd=None, env=None, usage_fn=None, usage_every_s=USAGE_EVERY_S):
    """runs the command (a list) once and gives how it ended, whether its answer matched, the time, the memory and the usage of every
    device meanwhile (the fields: hw-ai-probe explain benchmark).
    expected: the file with the right answer; answer: the file the program writes (None: its stdout); compare: a method of compare.METHODS (None:
    text); min_similarity_pct: how close is enough (None: 100); checker: a command (a list) that compares instead, for what the methods do
    not fit: it gets the answer and the expected files and prints the similarity, 0 to 100, as its last line; timeout_s: past it the
    program and its children are ended; env: variables added to those of this process; usage_fn(inventory): the reading of the devices
    (None = usage.sample)"""
    lit, t0 = screen.state(), time.perf_counter()
    command, chip = _command(command, 'program'), _chip(inventory, device)
    if checker is not None:
        checker = _command(checker, CHECKER)
        if compare is not None: raise Error('compare and checker were both given', 'use one of them: --compare <method> or --checker <command>')
        if not answer: raise Error('the checker compares files and the program was given no file to write', 'say where the program writes its answer: --answer <file>')
    method = CHECKER if checker else compare or 'text'
    if method not in (*_compare.METHODS, CHECKER) or compare == CHECKER:
        raise Error(f'unknown compare: {compare}', f"use one of: {', '.join(_compare.METHODS)}; or a program of yours: --checker <command>")
    if method == 'exact' and min_similarity_pct is not None:
        raise Error('compare exact takes no minimum similarity: the bytes are the same or not', 'use --compare text or words with --min-similarity-pct')
    minimum = None if method == 'exact' else _number_in(100 if min_similarity_pct is None else min_similarity_pct, 0, 100, 'minimum similarity',
                                                        'use a percentage above 0 and up to 100, e.g. --min-similarity-pct 90')
    _number_in(timeout_s, 0, MAX_TIMEOUT_S, 'timeout', f'use a positive number of seconds, up to {MAX_TIMEOUT_S}, e.g. --timeout-s 600')
    expected = _existing(expected, 'expected'); input = _existing(input, 'input') if input is not None else None
    with open(expected, 'rb') as f: expected_bytes = f.read()
    _compare.check_expected('exact' if checker else method, expected_bytes)
    if answer:
        answer = os.path.abspath(answer)
        if os.path.isdir(answer): raise Error('the answer is a folder', 'pass the file the program writes: --answer <file>')
        for path, name in ((expected, 'expected'), (input, 'input')):
            if path and same_file(answer, path):
                raise Error(f'the answer and the {name} are the same file: the program would overwrite it', 'choose another file for --answer')
    command, env = _filled(command, chip, input, answer), _environment(chip, env)
    if answer:
        try: os.makedirs(os.path.dirname(answer), exist_ok=True)
        except OSError as e: raise Error(f'could not create the folder of the answer: {e.strerror or e}', 'choose a writable path for --answer <file>') from None
    old = _signature(answer) if answer else None

    read = (lambda: usage_fn(inventory)) if usage_fn else lambda: _usage(inventory, device)
    try: before = read() or []
    except Exception: before = []                                   # noqa: BLE001 — a sensor that fails never stops the program
    readings, memory = [], []
    @contextlib.contextmanager
    def watch(pid, since):
        with _sampled(read, usage_every_s) as u, _sampled(lambda: processes.tree_memory_mb(pid, since), MEMORY_EVERY_S) as m: yield
        readings.extend(u); memory.extend(m)
    with tempfile.TemporaryDirectory(prefix='hw-ai-probe-', ignore_cleanup_errors=True) as scratch:
        work_file = os.path.join(scratch, 'work_s')
        done = _run(command, timeout_s, cwd, {**env, WORK_TIME_VARIABLE: work_file}, watch)
        reported, note = _reported_work(work_file, done['run_s'])

    end, similarity = _failure(done, timeout_s), None
    if end['status'] != 'ok': checked, check = False, 'not compared: the program failed'
    elif answer and _signature(answer) in (None, old): checked, check = False, 'the program did not write its answer in the file given'
    elif checker:
        similarity, why = _by_checker(checker, answer, expected, timeout_s, cwd, env)
        checked, check = _verdict(method, similarity, minimum, None) if why is None else (False, why)
    else:
        try:
            data = done['stdout']
            if answer:
                with open(answer, 'rb') as f: data = f.read()
            similarity, where = _compare.similarity(method, data, expected_bytes)
            checked, check = _verdict(method, similarity, minimum, where)
        except OSError as e: checked, check = False, f'the answer could not be read: {e.strerror or e}'       # the run is measured: it is not lost
        except _compare.TooLong as e: checked, check = False, f'{e}; use exact, or a checker of yours'
    profile = power.profile()
    return common.sanitize({
        'benchmark': 'custom', 'device': device, 'name': chip.get('name') if chip else None, **end,
        'result': {'run_s': round(done['run_s'], 3), 'reported_work_s': reported,
                   'process_memory_mb': _process_memory(memory), 'device_memory_mb': _device_memory(before, readings, device),
                   'similarity_pct': _shown(similarity) if similarity is not None and method != 'exact' else None},
        'compare': method, 'min_similarity_pct': minimum, 'checked': checked, 'check': check, **({'note': note} if note else {}),
        'usage': _summary(before, readings), 'sample_count': len(readings), 'power_source': power.source(),
        'power_profile': profile[0] if profile else None, 'power_profile_source': profile[1] if profile else None,
        'screen_state': screen.over(lit, screen.state()),
        'elapsed_s': round(time.perf_counter() - t0, 3)})
