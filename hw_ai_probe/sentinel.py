"""Run sentinel: measures the time spent, says whether a run got stuck and records the errors,
in logs an AI can audit. Isolated from the rest of the library (standard library
only): it can become a library of its own the day someone wants just it. No state: everything goes to the JSONL log the caller points to.

  with Run(log, 'job-1', task='task-a', device='gpu.0', expected_s=60, heartbeat_max_s=120) as ex:
      ...; ex.heartbeat('frame 10/49')
  watch_process(log, 'job-1', [cmd...], expected_s=60, timeout_s=600)   → each output line is a sign of life
  health(log)       → the state of each run (state(events) for one): ok, error, running, stalled (no sign of life or far beyond the expected time)
  events(log, run)  → the events of a run (for auditing)

run is the id of the run, chosen by whoever starts it: it goes in every event, so a program can link its own records to these. Each run
needs an id of its own (a UUID, for example): two uses of the same id in the same log are read as a single run.

Events (in English, one per line): start, heartbeat, end (status ok), error (error_class, message, exit_code).
Temperatures: Run(..., sensors=fn) and watch_process(..., sensors=fn), fn() → [{'device', 'temperature_c'}] (in the library:
hw_ai_probe.usage.temperatures); read at the start, at the end and on the heartbeats spaced by sensors_every_s; the run state keeps the
peak of each device (peak_temperatures). A sensor that fails never stops the run.
Memory: Run(..., memory=fn) and watch_process(..., memory=fn), fn(device) → an object that follows the program (in the library:
hw_ai_probe.run_memory.watcher(inventory)): follow(pid, since, own), peaks() → {'process_memory_mb', 'device_memory_mb'} and stop(). The end,
the error and the heartbeats after a new peak carry the peaks so far, and so does the run state (ADR-0034)."""
import collections, datetime, json, math, os, queue, re, subprocess, sys, threading, time

from hw_ai_probe.contract import TIME_FORMAT

SLOW_FACTOR = 3.0                 # more than 3× the expected time without finishing: stalled
RECENT_HEARTBEAT_S = 60          # a sign of life newer than this holds back 'lost' (the process grandchildren still write)
START_DIFFERENCE_S = 2.0          # a pid with a different birth time is another process (Windows reuses pids)
TIMEOUT_EXIT_CODE = 124       # the same code as coreutils timeout
LINES_TO_CLASSIFY = 40      # the last output lines that explain the error
MESSAGE_SIZE = 300
SENSORS_EVERY_S = 10.0       # the temperatures go with a heartbeat at most this often (the start and the end always have them)
END_WAIT_S = 5.0             # after a process is ended, how long to wait for it to go: one stuck inside a driver may never go
PS_TIMEOUT_S = 10            # macOS: ps answers in milliseconds; past this it is stuck and the start time stays unknown
MEMORY_PEAKS = ('process_memory_mb', 'device_memory_mb')
MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')   # as ps writes them in the C locale

CLASSES = (  # (class, patterns) — the first one that matches wins; order matters: "CUDA error: out of memory" is an out-of-memory
    ('interrupted', (r'KeyboardInterrupt',)),
    ('timeout', (r'TimeoutError', r'timed out', r'\btimeout\b')),
    ('out_of_memory', (r'out of memory', r'MemoryError', r'bad_alloc', r'OutOfMemory', r'not enough memory', r'ERROR_NOT_ENOUGH_MEMORY')),
    ('device_lost', (r'device lost', r'device removed', r'nvlddmkm', r'DXGI_ERROR_DEVICE', r'VK_ERROR_DEVICE_LOST')),
    ('device_error', (r'CUDA error', r'illegal memory access', r'CL_[A-Z_]+', r'VK_ERROR_', r'cuDNN error')),
    ('missing_file', (r'FileNotFoundError', r'No such file', r'cannot find the (file|path)')),
)


def classify(text):
    """the error class from the text (exception or end of the output); 'unknown' when no pattern matches"""
    for klass, patterns in CLASSES:
        if any(re.search(p, text or '', re.I) for p in patterns): return klass
    return 'unknown'


def explain_exit(code, text):
    """(error class, message) of a command that ended with a nonzero code, from the end of its output"""
    klass = classify(text); head = f'exit code {code}'                # the code first: the output alone may say nothing
    message = f'{head}: {text[-(MESSAGE_SIZE - len(head) - 2):]}' if text.strip() else head
    return klass if klass != 'unknown' else 'nonzero_exit', message


def _reading(x):
    """{'device', 'temperature_c'} when x is a valid reading (a device and a finite number), else None"""
    if not isinstance(x, dict) or x.get('device') is None: return None
    t = x.get('temperature_c')
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t): return None
    return {'device': str(x['device']), 'temperature_c': t}


def _whole_mb(x):
    """is x a valid peak (a whole number of MB)?"""
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _iso(t): return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime(TIME_FORMAT)   # the library format: ISO 8601 UTC with Z


def _iso_or_none(t): return _iso(t) if t is not None else None


def _t(iso): return datetime.datetime.fromisoformat(iso.replace('Z', '+00:00')).timestamp()


def _write(log, event):
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    with open(log, 'a', encoding='utf-8') as f: f.write(json.dumps(event, ensure_ascii=False) + '\n')


class Run:
    """a watched run: start on entering, heartbeat on each heartbeat(), end or error on leaving (the error propagates)"""
    def __init__(self, log, run, task=None, device=None, expected_s=None, heartbeat_max_s=None, clock=time.time, sensors=None,
                 sensors_every_s=SENSORS_EVERY_S, memory=None):
        self.log, self.run, self.clock = log, run, clock
        self.sensors, self.sensors_every_s, self.read_at = sensors, sensors_every_s, None
        self.memory, self.watch, self.written_peaks = memory, None, {}      # watch: what follows the memory while the run lasts
        self.extra = {k: v for k, v in (('task', task), ('device', device), ('expected_s', expected_s), ('heartbeat_max_s', heartbeat_max_s))
                      if v is not None}
        self.t0 = None

    def _temperatures(self, always=False):
        """the sensors now ([{'device', 'temperature_c'}]), or None: no sensors, too soon after the last reading, or a failure"""
        now = self.clock()
        if not self.sensors or (not always and self.read_at is not None and now - self.read_at < self.sensors_every_s): return None
        self.read_at = now
        try: readings = list(self.sensors() or [])
        except Exception: return None                               # noqa: BLE001 — a sensor that fails never stops the run
        return [r for r in map(_reading, readings) if r] or None

    def _follow_memory(self, pid, own=False):
        try: self.watch and self.watch.follow(pid, process_start(pid), own)
        except Exception: self.watch = None                         # noqa: BLE001 — a sensor that fails never stops the run

    def _memory_peaks(self):
        """the memory peaks so far, or {} when none changed since the last event that had them"""
        try: peaks = {k: v for k, v in self.watch.peaks().items() if k in MEMORY_PEAKS and _whole_mb(v)} if self.watch else {}
        except Exception: return {}                                 # noqa: BLE001
        if peaks == self.written_peaks: return {}
        self.written_peaks = peaks; return peaks

    def stop_memory(self):
        """no more memory readings: the run ended, or whoever watched it gave up"""
        try: self.watch and self.watch.stop()
        except Exception: pass                                      # noqa: BLE001

    def _event(self, event, sensors=None, **fields):
        """writes the event; sensors: None (no reading), 'due' (if SENSORS_EVERY_S passed) or 'always'. The time is taken before the
        sensors are read: a reading takes seconds on Windows and is not the run's time"""
        now = self.clock()
        e = {'event_at': _iso(now), 'run': self.run, 'event': event}
        if self.t0 is not None and event != 'start': e['elapsed_s'] = round(now - self.t0, 1)
        if event in ('end', 'error'): self.stop_memory(); self.written_peaks = {}        # the last event always has the peaks
        if sensors: fields.update(temperatures=self._temperatures(always=sensors == 'always'), **self._memory_peaks())
        e.update({k: v for k, v in fields.items() if v is not None}); _write(self.log, e)

    def __enter__(self):
        temperatures = self._temperatures(always=True)     # before the clock starts: reading the sensors is not the run's time
        try: self.watch = self.memory(self.extra.get('device')) if self.memory else None     # also before: it reads what the chip already holds
        except Exception: self.watch = None                # noqa: BLE001
        self.t0 = self.clock()                             # the pid and the time the process was born (health checks whether it is still alive)
        self._event('start', pid=os.getpid(), pid_started_at=_iso_or_none(process_start(os.getpid())), **self.extra,
                    temperatures=temperatures)
        self._follow_memory(os.getpid(), own=True); return self

    def process(self, pid):
        """the process that does the work (the child of watch_process): the one health checks and whose memory counts"""
        self._follow_memory(pid)
        self._event('process', pid=pid, pid_started_at=_iso_or_none(process_start(pid)))

    def heartbeat(self, message=None):
        self._event('heartbeat', sensors='due', message=(message or None) and str(message)[:MESSAGE_SIZE])

    def error(self, text, exit_code=None, klass=None):
        self._event('error', sensors='always', error_class=klass or classify(text), message=(text or '')[-MESSAGE_SIZE:] or None,
                    exit_code=exit_code)

    def tail(self): self._event('end', sensors='always', status='ok')

    def __exit__(self, kind, value, tb):
        if kind is None: self.tail()
        else: self.error(f'{kind.__name__}: {value}' if str(value) else kind.__name__)
        return False


def _end_tree(pid):
    """the process THIS library opened and its children, by PID (never by name)"""
    if os.name == 'nt': subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
    else:
        import signal
        try: group = os.getpgid(pid)
        except OSError: group = pid                    # it already ended; its session, which has its pid, may still have children in it
        try: os.killpg(group, signal.SIGKILL)
        except OSError: pass


def watch_process(log, run, cmd, task=None, device=None, expected_s=None, timeout_s=None, heartbeat_max_s=None, cwd=None, env=None,
                    heartbeat_every_s=0.0, echo=None, output_file=None, sensors=None, sensors_every_s=SENSORS_EVERY_S, memory=None, end_tree=None):
    """runs the watched command: each output line is a sign of life (at most one per heartbeat_every_s); past timeout_s,
    it ends the tree by PID and returns TIMEOUT_EXIT_CODE, also when the system could not end it (the message says so) and when the command
    ended and a child of it still holds the output; a nonzero code becomes an error classified from the output. An exception here (Ctrl+C, an
    echo that fails) ends the tree too, and propagates.
    echo: a function that receives each line (without the line ending), so the output keeps showing up for the caller (e.g. print)
    output_file: stdout goes whole to this file (the program RESULT, e.g. a JSON) and stderr is what gets watched
    sensors: the temperatures of the run; memory: its memory peaks (see the top of this module)
    end_tree(pid, since): what ends the command, started at 'since' (None: it and the children in its session; in the library:
    hw_ai_probe.processes.end_tree, which also reaches those in a session of their own)"""
    ex = Run(log, run, task=task, device=device, expected_s=expected_s, heartbeat_max_s=heartbeat_max_s, sensors=sensors,
             sensors_every_s=sensors_every_s, memory=memory); ex.__enter__()
    try: return _watch(ex, cmd, timeout_s, cwd, env, heartbeat_every_s, echo, output_file, end_tree or (lambda pid, since: _end_tree(pid)))
    finally: ex.stop_memory()


def _watch(ex, cmd, timeout_s, cwd, env, heartbeat_every_s, echo, output_file, end_tree):
    """starts the command of a run already open and follows it to its end; gives its exit code"""
    extra = {} if os.name == 'nt' else {'start_new_session': True}
    result, since = open(output_file, 'w', encoding='utf-8') if output_file else None, time.time()
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=result or subprocess.PIPE, stderr=subprocess.PIPE if result else subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1, **extra)
    except BaseException as e:
        if result: result.close()
        ex.error(f'{type(e).__name__}: {e}'); raise
    born = process_start(p.pid)
    watched = p.stderr if result else p.stdout
    lines, tail = queue.Queue(), collections.deque(maxlen=LINES_TO_CLASSIFY)
    reader = threading.Thread(target=lambda: [lines.put(l) for l in watched] and None, daemon=True)
    def end():
        """ends the command and says whether it is gone. After it ended by itself its pid may already belong to another program"""
        now = process_start(p.pid)
        if None in (born, now) or abs(now - born) <= START_DIFFERENCE_S: end_tree(p.pid, since)
        try: p.wait(END_WAIT_S); return True
        except subprocess.TimeoutExpired: return False
    try:
        ex.process(p.pid); reader.start()
        return _follow(p, ex, lines, tail, reader, echo, heartbeat_every_s, timeout_s, end)
    except BaseException as e:                                      # Ctrl+C reaches only this process: the command is in its own session
        end(); ex.error(f'{type(e).__name__}: {e}'); raise
    finally:
        if result: result.close()


def _follow(p, ex, lines, tail, reader, echo, heartbeat_every_s, timeout_s, end):
    """the watcher loop: signs of life from the watched output, the time limit and the end (ok or a classified error)"""
    t0, last = time.time(), 0.0
    while True:
        try: l = lines.get(timeout=.2)
        except queue.Empty: l = None
        if l is not None:
            tail.append(l.rstrip())
            if echo: echo(l.rstrip('\r\n'))
            if time.time() - last >= heartbeat_every_s: ex.heartbeat(l.strip()); last = time.time()
        elif p.poll() is not None and not reader.is_alive() and lines.empty(): break
        if timeout_s is not None and time.time() - t0 > timeout_s and (p.poll() is None or reader.is_alive()):
            how = f'stopped pid {p.pid} and its children' if end() else f'pid {p.pid} was asked to end and is still running'
            ex.error(f'TimeoutError: passed {timeout_s} s; {how}', klass='timeout')
            return TIMEOUT_EXIT_CODE
    code = p.wait()
    if code == 0: ex.tail()
    else:
        klass, message = explain_exit(code, '\n'.join(tail)); ex.error(message, exit_code=code, klass=klass)
    return code


def events(log, run=None):
    """the log events (of one run, if 'run'); a broken line is skipped"""
    if not os.path.exists(log): return []
    out = []
    with open(log, encoding='utf-8', errors='replace') as f: lines = f.readlines()
    for row in lines:
        try: e = json.loads(row)
        except ValueError: continue
        if isinstance(e, dict) and (run is None or e.get('run') == run): out.append(e)
    return out


def _kernel32():
    import ctypes
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p; k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    return k


def lstart_to_epoch(text):
    """the lstart of ps, asked in UTC and in the C locale ('Tue Dec 15 02:31:23 2026') → seconds since 1970; None if it is not that"""
    try:
        _, month, day, clock, year = text.split()
        hour, minute, second = (int(x) for x in clock.split(':'))
        return datetime.datetime(int(year), MONTHS.index(month) + 1, int(day), hour, minute, second, tzinfo=datetime.timezone.utc).timestamp()
    except (AttributeError, ValueError): return None


def _lstart(pid):
    """when the process started, as ps writes it (macOS). ps writes it in the time zone and language of its environment, so it is
    asked in UTC and in the C locale: the same text on every machine. None if ps is missing, failed or the process is gone"""
    try:
        r = subprocess.run(['ps', '-p', str(int(pid)), '-o', 'lstart='], capture_output=True, text=True, timeout=PS_TIMEOUT_S,
                           env={**os.environ, 'LC_ALL': 'C', 'TZ': 'UTC'})
    except (OSError, ValueError, subprocess.SubprocessError): return None
    return r.stdout if r.returncode == 0 else None


def process_start(pid, system=None, ps=None):
    """the time the process was born (seconds since 1970), so a reused pid is not mistaken for it; None if it cannot be known.
    Windows: GetProcessTimes; Linux: /proc; macOS: ps, to the second. system: sys.platform, to say which system this is; ps: the
    function that gives the lstart of ps on macOS"""
    try:
        if (system or sys.platform) == 'darwin': return lstart_to_epoch((ps or _lstart)(pid))   # macOS has no /proc
        if os.name == 'nt':
            import ctypes
            k = _kernel32(); h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
            if not h: return None
            try:
                created, x1, x2, x3 = (ctypes.c_uint64() for _ in range(4))
                if not k.GetProcessTimes(h, ctypes.byref(created), ctypes.byref(x1), ctypes.byref(x2), ctypes.byref(x3)): return None
                return round(created.value / 1e7 - 11644473600, 1)                # FILETIME (100 ns since 1601) → 1970
            finally: k.CloseHandle(h)
        with open(f'/proc/{int(pid)}/stat', encoding='utf-8') as f: fields = f.read().rsplit(')', 1)[1].split()
        with open('/proc/stat', encoding='utf-8') as f: boot = next(int(l.split()[1]) for l in f if l.startswith('btime'))
        return round(boot + int(fields[19]) / os.sysconf('SC_CLK_TCK'), 1)
    except (OSError, ValueError, IndexError, StopIteration, AttributeError): return None


def process_alive(pid, start=None):
    """does the process still exist (and, if 'start' was given, is it the same one: born at the same time)? Windows: OpenProcess + GetExitCodeProcess;
    others: signal 0"""
    if os.name == 'nt':
        import ctypes
        k = _kernel32(); h = k.OpenProcess(0x1000, False, int(pid))
        if not h: return ctypes.get_last_error() == 5                              # no permission to look: it exists
        try:
            code = ctypes.c_ulong()
            alive = bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
        finally: k.CloseHandle(h)
    else:
        try: os.kill(int(pid), 0); alive = True
        except ProcessLookupError: alive = False
        except PermissionError: alive = True
    if alive and start is not None:
        now = process_start(pid)
        if now is not None and abs(now - start) > START_DIFFERENCE_S: return False   # the pid was reused by another process
    return alive


def state(evs, now=None, alive=None):
    """the state of one run from its own events: ok, error, running, stalled or lost. Lost only when no process of the run is
    alive (the watcher that wrote start, and the child it ran) and nothing was written for a while (the grandchildren still write)"""
    now = time.time() if now is None else now; alive = alive or process_alive
    start_event = next((e for e in evs if e.get('event') == 'start'), evs[0]); last_event = evs[-1]
    r = {'run': start_event.get('run'), 'task': start_event.get('task'), 'device': start_event.get('device'),
         'started_at': start_event.get('event_at'), 'expected_s': start_event.get('expected_s')}
    if last_event.get('event') == 'end': r.update(status='ok', elapsed_s=last_event.get('elapsed_s'))
    elif last_event.get('event') == 'error':
        r.update(status='error', elapsed_s=last_event.get('elapsed_s'), error_class=last_event.get('error_class'), problem=last_event.get('message'))
    else:
        elapsed = round(now - _t(start_event['event_at']), 1); stalled_s = round(now - _t(last_event['event_at']), 1); r.update(status='running', elapsed_s=elapsed)
        with_pid = [e for e in evs if e.get('event') in ('process', 'start') and e.get('pid')]
        is_alive = lambda e: alive(e['pid'], _t(e['pid_started_at']) if e.get('pid_started_at') else None)
        if with_pid and stalled_s > RECENT_HEARTBEAT_S and not any(is_alive(e) for e in with_pid):
            r.update(status='lost', problem=f'process {with_pid[-1]["pid"]} is gone without an end event')
        elif start_event.get('heartbeat_max_s') and stalled_s > start_event['heartbeat_max_s']:
            r.update(status='stalled', problem=f'no heartbeat for {stalled_s:.0f} s (limit {start_event["heartbeat_max_s"]} s)')
        elif start_event.get('expected_s') and elapsed > SLOW_FACTOR * start_event['expected_s']:
            r.update(status='stalled', problem=f'running for {elapsed:.0f} s, expected {start_event["expected_s"]} s')
    peaks = {}
    for e in evs:                                                     # the log may come from other code: only valid readings count
        temps = e.get('temperatures')
        for x in filter(None, map(_reading, temps if isinstance(temps, list) else [])):
            peaks[x['device']] = max(peaks.get(x['device'], x['temperature_c']), x['temperature_c'])
    if peaks: r['peak_temperatures'] = [{'device': k, 'temperature_c': peaks[k]} for k in sorted(peaks, key=str)]
    for k in MEMORY_PEAKS:                                            # each one is the peak so far: the last one holds
        peak = next((e[k] for e in reversed(evs) if _whole_mb(e.get(k))), None)
        if peak is not None: r[k] = peak
    return r


def health(log, now=None, alive=None):
    """the state of each run in the log: ok, error, running, stalled or lost (the process vanished without an end), with the reason, in
    the order they started"""
    now = time.time() if now is None else now; by_run = {}
    for e in events(log): by_run.setdefault(e.get('run'), []).append(e)
    return [{**state(evs, now, alive), 'run': run} for run, evs in by_run.items()]
