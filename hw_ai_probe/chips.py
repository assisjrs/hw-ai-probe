"""What the benchmarks that run one job on each chip share (concurrency, vram, image, video): which chips are measured and by
which runtime, the process of the job, and the conditions of the measure. It measures, it does not decide: every chip asked for is
measured, in the inventory order (ADR-0001)."""
import json, os, queue, subprocess, threading, time

from hw_ai_probe import ai, power, processes, screen
from hw_ai_probe.console import Error
from hw_ai_probe.inventory import backends as _backends, common

ROW_START = ('device', 'name', 'backend')
ROW_END = {'peak_temperature_c': None, 'peak_cpu_temperature_c': None, 'checked': False, 'check': None, 'problem': None, 'hint': None}


def job_plugins(job):
    """{backend: plugin} of the plugins whose JOBS has this job ('load', 'vram', 'image')"""
    return {name: mod for name, mod in _backends.discover() if job in getattr(mod, 'JOBS', {})}


def runtimes_of(d, plugins, asked=None):
    """[(backend, target, plugin)] of the runtimes of this chip that can run the job, in the chip's backend order; one that was not
    made for the chip only when asked for (the runtimes of --backend; ADR-0035)"""
    return [(b['name'], ai._target(b), plugins[b['name']]) for b in _backends.usable(d, plugins.items(), asked) if b['name'] in plugins]


def no_runtime(d, plugins, backends=None):
    """the problem and the hint of a chip that no installed runtime can take for this job"""
    names = [b for b in backends or plugins if b in plugins]
    able = [b for b, _, _ in runtimes_of(d, plugins, backends) if b in names]
    hints = _backends.measure_hints()
    missing = [b for b in _backends.measuring(d) if b in names] or able
    listed = {**d, 'backends': [b for b in d.get('backends') or [] if b['name'] in plugins]}
    on_request = None if backends else _backends.on_request_hint(listed, plugins.items())
    if not missing: return {'problem': 'no runtime of this library runs this benchmark on this device', 'hint': on_request}
    return {'problem': 'no installed runtime can run this benchmark on this device',
            'hint': '; '.join(x for x in (_backends.hint_text(d, hints, [b for b in missing if b in hints]), on_request) if x) or None}


def on_a_runtime(ctx, d, job, plugins, backends, args, run):
    """run(command, backend, target) with the first runtime of the chip that has a Python here; without one, what to install"""
    unplaced = None
    for backend, target, mod in runtimes_of(d, plugins, backends):
        if backends and backend not in backends: continue
        problem = _backends.unplaced(target, mod)
        if problem: unplaced = unplaced or problem; continue
        cmd = mod.job_command(ctx, target, job, args)
        if not cmd: continue
        r = {'backend': backend, **run(cmd, backend, target)}
        warning = None if r.get('problem') else _backends.foreign_hint(d, backend)
        return {**r, 'hint': warning} if warning else r
    return unplaced or no_runtime(d, plugins, backends)


def last_json(text):
    """the object of the last line that is one (a runtime may print its own warnings), or None"""
    for line in reversed((text or '').strip().splitlines()):
        try: v = json.loads(line)
        except ValueError: continue
        if isinstance(v, dict): return v
    return None


def run_job(ctx, cmd, timeout_s, what):
    """one job to the end: its answer, or the problem when it gave none"""
    return last_json(ctx.run_cmd(cmd, timeout_s)) or {'problem': f'the {what} measurement gave no answer (timeout or crash)',
                                                      'hint': 'run it again; if it repeats, update the device driver and the runtime'}


class Job:
    """a job that waits for its start: it answers {"ready": true} when it is set up, starts at the line written to it and answers
    again at the end; before the start it may be told to keep more (the lines are those of backends/_load_steps.py). Only the
    process opened here is ever stopped"""
    def __init__(self, cmd):
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                        encoding='utf-8', errors='replace', env={**common.quiet_env(), **os.environ})
        self.lines = queue.Queue(); self.reader = threading.Thread(target=self._read, daemon=True); self.reader.start()

    def _read(self):
        for line in self.process.stdout: self.lines.put(line)
        self.lines.put(None)

    def answer(self, deadline):
        """the next object the job prints until the deadline (perf_counter); a job that ended or stood still gives a problem"""
        while True:
            try: line = self.lines.get(timeout=max(0.0, deadline - time.perf_counter()))
            except queue.Empty: return {'problem': 'it did not answer in time'}
            if line is None: return {'problem': f'its process ended with exit code {self.process.wait()}'}
            v = last_json(line)
            if v: return v

    def _tell(self, line):
        try: self.process.stdin.write(line + '\n'); self.process.stdin.flush()
        except OSError: pass                                              # it already ended: answer() says so

    def start(self): self._tell('go')

    def add(self, count):
        """asks the job to keep 'count' more pieces; it answers ready again, with how many it keeps"""
        self._tell(f'add {count}')

    def memory_mb(self):
        """the RAM its process and the ones it opened hold now, in MB (the Python of an environment may be a launcher that opens
        the real one); None when it cannot be read"""
        held = processes.tree_memory_mb(self.process.pid); return held[0] if held else None

    def close(self):
        """ends the process, if it still runs, and waits for it: the next measure finds the chip memory free"""
        try: self.process.stdin.close()
        except OSError: pass
        try: self.process.wait(timeout=10)
        except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        self.reader.join(5); self.process.stdout.close()


def run(name, inv, measure, empty, devices=None, only=None, temperatures_fn=None, power_source_fn=None, power_profile_fn=None):
    """measures each chip with measure(device) → {'backend', the fields of the row, 'tests': […]} and returns the whole result:
    a row per chip, the tests of all, the conditions (ADR-0018). empty: {field: value} of a row that measured nothing; only(device):
    which chips the benchmark is about (None = all)"""
    lit, t0 = screen.state(), time.perf_counter(); rows, tests = [], []
    read = temperatures_fn or (lambda: ai._temperatures(inv))
    cpus = [x['id'] for x in inv.get('devices') or [] if x['type'] == 'cpu']
    for d in inv.get('devices') or []:
        if d['type'] not in ai.AI_TYPES or (devices and d['id'] not in devices) or (only and not only(d)): continue
        with ai._peaks(read) as peaks: m = measure(d)
        heat = [peaks[i] for i in cpus if i in peaks]
        row = {'device': d['id'], 'name': d.get('name'), 'backend': None, **empty, **ROW_END,
               'peak_temperature_c': peaks.get(d['id']), 'peak_cpu_temperature_c': max(heat) if heat else None}
        row.update({k: v for k, v in m.items() if k in row}); rows.append(row)
        tests += [{'device': d['id'], 'backend': row['backend'], **t} for t in m.get('tests') or []]
    measured = [r for r in rows if r['backend']]
    profile = (power_profile_fn or ai._power_profile)()
    return {'benchmark': name, 'devices': rows, 'tests': tests, 'elapsed_s': round(time.perf_counter() - t0, 1),
            'power_source': (power_source_fn or power.source)(), 'power_profile': profile[0] if profile else None,
            'power_profile_source': profile[1] if profile else None, 'screen_state': screen.over(lit, screen.state()), 'checked': bool(measured) and all(r['checked'] for r in measured)}


def check_backends(inv, devices, plugins, backends):
    """--backend that measures none of the chips asked for is an error before measuring, as in run benchmark ai"""
    if not backends: return
    chips = [d for d in inv.get('devices') or [] if d['type'] in ai.AI_TYPES and (not devices or d['id'] in devices)]
    without = [d for d in chips if not {b for b, _, _ in runtimes_of(d, plugins, backends)} & set(backends)]
    if without and (devices or len(without) == len(chips)):
        d = without[0]; own = [b for b, _, _ in runtimes_of(d, plugins) or runtimes_of(d, plugins, plugins)]
        raise Error(f"{d['id'] if devices else 'no device of this machine'} is {'not ' if devices else ''}measured by {', '.join(backends)}",
                    f"measure it with: --backend {','.join(own)}" if own else 'no runtime of this library runs this benchmark on it')
