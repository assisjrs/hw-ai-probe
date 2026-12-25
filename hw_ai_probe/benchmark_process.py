"""A benchmark in a process of its own, with a time limit: a driver that hangs stops that process, not the program that asked for the measure
(ADR-0037). It is the command run benchmark, with the same names, options, checks and result.

  run('ai', ['gpu.0'], {'seconds': 1}, timeout_s=900)                                   the dict of: run benchmark ai gpu.0 --seconds 1 -o json
  run('custom', ['gpu.1'], {'expected': 'e.txt'}, command=['python', 'my.py'])          the program that goes after --

A wrong call, a benchmark that fails and one past the limit raise Error, with the hint of what to do next."""
import collections, json, os, sys, tempfile, time, uuid

from hw_ai_probe import benchmarks, commands, custom, processes, sentinel
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import common

DEFAULT_TIMEOUT_S = 1800.0      # the whole benchmark, every chip included
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the child runs this same copy of the library, wherever the caller got it from, and imports nothing from the folder it runs in
START = ("import sys; root = sys.argv.pop(1); sys.path[:] = [p for p in sys.path if p]; root in sys.path or sys.path.insert(0, root); "
         "from hw_ai_probe import benchmark_process; sys.exit(benchmark_process.main(sys.argv[1:]))")
TIMEOUT_HINT = ('give it more time (timeout_s), or measure one chip at a time; if a chip that used to finish no longer does, its driver may be stuck: '
                'restart the machine')
STUCK_HINT = 'the driver holds that process: restart the machine before measuring this chip again'


def main(argv):
    """the child: the command as the console runs it; an error also goes to stderr, which is what the log of the run keeps"""
    import io
    from hw_ai_probe.__main__ import console
    out = io.StringIO(); code = console().run(argv, output=out); print(out.getvalue(), end='', flush=True)
    if code: print(f"error: {(_answer(out.getvalue()) or {}).get('error')}", file=sys.stderr)
    return code


def _python():
    """(the Python of the child, the variables it needs). On Windows the python.exe of a virtual environment only starts the real one, in another
    process: its PID is not the one in the names of the temporary files. So the real one is opened here and told which environment it is of, as
    multiprocessing does"""
    real = getattr(sys, '_base_executable', None)
    if os.name != 'nt' or not real or os.path.normcase(real) == os.path.normcase(sys.executable): return sys.executable, {}
    return real, {'__PYVENV_LAUNCHER__': sys.executable}


def _child(argv): return [_python()[0], '-c', START, ROOT, *argv]


def _answer(text):
    """the object printed by the command, or None"""
    try: r = json.loads(text)
    except ValueError: return None
    return r if isinstance(r, dict) else None


def _arguments(name, devices, options, command):
    value = lambda v: ','.join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
    given = [f"--{k.replace('_', '-')}" + ('' if v is True else f'={value(v)}') for k, v in (options or {}).items() if v is not None]
    after = ['--', *custom._command(command, 'program')] if command is not None else []
    return ['run', 'benchmark', str(name), *([devices] if isinstance(devices, str) else map(str, devices or ())), *given, '-o', 'json', *after]


def _still_running(started):
    """the first pid of {pid: its birth time} that did not go within sentinel.END_WAIT_S of being ended, or None"""
    limit = time.monotonic() + sentinel.END_WAIT_S
    while True:
        left = next((p for p, start in started.items() if sentinel.process_alive(p, start) and not processes.is_zombie(p)), None)
        if left is None or time.monotonic() > limit: return left
        time.sleep(.05)


def _clean(log, run, folder, cwd):
    """removes the temporary files that the child, ended before it could do it, left in the folder of the option --folder"""
    pid = next((e.get('pid') for e in reversed(sentinel.events(log, run)) if e.get('event') == 'process'), None)
    if pid and folder: benchmarks.remove_scratch(os.path.join(cwd or os.curdir, os.path.expanduser(str(folder))), pid)


def _failure(code, answer, tail, timeout_s, stuck):
    """the Error of a benchmark that did not answer: the one the command gave or, without it, how its process ended"""
    if code == sentinel.TIMEOUT_EXIT_CODE:
        if stuck: return Error(f'the benchmark passed {timeout_s:g} s and could not be stopped: a process of it is still running (pid {stuck})', STUCK_HINT)
        return Error(f'the benchmark passed {timeout_s:g} s; its process and the children of it were stopped', TIMEOUT_HINT)
    if answer and answer.get('error'): return Error(answer['error'], answer.get('hint') or custom.OTHER_HINT)
    if code == 0: return Error('the benchmark ended and gave no result', custom.OTHER_HINT)
    end = custom._failure({'exit_code': code, 'stdout': b'', 'stderr': '\n'.join(tail).encode()}, timeout_s)
    return Error(common.sanitize(f"the process of the benchmark failed: {end['problem']}"), end['hint'])


def run(benchmark, devices=(), options=None, command=None, timeout_s=DEFAULT_TIMEOUT_S, log=None, run=None, cwd=None, env=None, echo=None, warn=None, **watch):
    """runs the benchmark in a child process and gives the dict of its -o json. Error: what the command refuses (before measuring), a child that
    failed, or the time limit, past which the child and its descendants are ended by PID.
    devices: the ids of the chips (none: what the command measures without them); options: those of the command, {'size_mb': 64} for --size-mb 64
    (None: not given; a list: its values with commas); command: the program of run benchmark custom, a list; timeout_s: the limit of the whole
    benchmark (that of the program of custom is an option of it, and has to fit in this one);
    log, run: the sentinel log to write and the id of this run in it (without a log nothing is kept; without an id it gets one of its own); cwd: the
    folder of the child, from which the relative paths of the options count; env: variables added to those of this process; echo(line): each
    line the child writes on stderr; warn({'source', 'problem', 'hint'}): each warning of the command, such as a machine on battery (None: on
    stderr); watch: what else sentinel.watch_process takes (task, device, expected_s, heartbeat_max_s, heartbeat_every_s, sensors,
    sensors_every_s, memory). A benchmark writes almost nothing while it measures: to notice a slow one use expected_s, not heartbeat_max_s"""
    custom._number_in(timeout_s, 0, custom.MAX_TIMEOUT_S, 'timeout', f'use a positive number of seconds, up to {custom.MAX_TIMEOUT_S}, e.g. timeout_s=1800')
    argv, tail, started = _arguments(benchmark, devices, options, command), collections.deque(maxlen=sentinel.LINES_TO_CLASSIFY), {}
    def line(text):
        tail.append(text); warning = commands.read_warning(text)
        if warning: (warn or commands._warn)(warning)
        if echo: echo(text)
    with tempfile.TemporaryDirectory(prefix='hw-ai-probe-', ignore_cleanup_errors=True) as scratch:
        result, log, run = os.path.join(scratch, 'result.json'), log or os.path.join(scratch, 'runs.jsonl'), run or f'benchmark-{uuid.uuid4()}'
        code = left = None
        try:
            code = sentinel.watch_process(log, run, _child(argv), timeout_s=timeout_s, cwd=cwd, env={**os.environ, **(env or {}), **_python()[1]}, echo=line, output_file=result,
                                          end_tree=lambda pid, since: started.update(processes.end_tree(pid, since)),
                                          **{'task': f'benchmark {benchmark}', **watch})
            with open(result, encoding='utf-8', errors='replace') as f: answer = _answer(f.read())
        except OSError as e:
            raise Error(common.sanitize(f'could not run the benchmark: {e}'), 'check the folder in cwd and the file in log') from None
        finally:
            if code != 0: left = _still_running(started); _clean(log, run, (options or {}).get('folder'), cwd)
    if code == 0 and answer is not None: return answer
    raise _failure(code, answer, tail, timeout_s, left)
