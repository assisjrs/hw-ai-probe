"""The memory a program takes while it runs: the RAM of it and its children, and how much more of its chip was in use than before it.

  Run(log, 'job-1', device='gpu.0', memory=run_memory.watcher(inventory))      the peaks go into the log and the run state (see sentinel)
  Sampler(read, every_s)                                                       readings in a thread while a block runs

The rules of the two peaks (process_peak_mb, device_used_mb, growth_mb) are the same for a watched run and for run benchmark custom."""
import threading

from hw_ai_probe import processes

MEMORY_EVERY_S = 0.25           # the RAM of the program is read this often
USAGE_EVERY_S = 1.0             # the usage of the devices is read this often (one reading takes up to half a second)
SENSOR_WAIT_S = 5.0             # past this, a stuck reading is left behind when the program ends


class Sampler:
    """calls read() in a thread, once at once and then every every_s, from start() (or entering the block) to stop() (or leaving it).
    readings: what it gave, complete after the end; an empty reading and one that fails are skipped, and one stuck past SENSOR_WAIT_S is
    left behind"""
    def __init__(self, read, every_s):
        self.read, self.every_s, self.readings, self._ended = read, every_s, [], threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(self.readings,), daemon=True)

    def _loop(self, readings):
        while True:
            try: x = self.read()
            except Exception: x = None                              # noqa: BLE001 — a sensor that fails never stops the program
            if x: readings.append(x)
            if self._ended.wait(self.every_s): return

    def start(self): self._thread.start(); return self

    def end(self):
        """asks for the end without waiting for the reading under way"""
        self._ended.set()

    def stop(self):
        self.end(); self._thread.join(SENSOR_WAIT_S)
        self.readings = list(self.readings)                         # a stuck reading that comes back later changes nothing

    def __enter__(self): return self.start()

    def __exit__(self, *_): self.stop()


def process_peak_mb(readings, had=0):
    """the most RAM of the whole tree at one moment, or of a single process between two readings when that is more, from the readings of
    processes.tree_memory_mb; None when not read. had: the peak a process already had before the run, which is not of the run"""
    return round(max(max(now, peak if peak > had else 0) for now, peak in readings)) if readings else None


def device_used_mb(rows, device):
    """the memory in use in the chip, its own plus the shared, from the rows of usage.read(); None when not read"""
    values = [x for r in rows or [] if r['device'] == device for x in (r.get('memory_used_mb'), r.get('shared_memory_used_mb')) if x is not None]
    return sum(values) if values else None


def growth_mb(before, during):
    """how much more memory was in use at the peak (during: a list of device_used_mb) than before the program; None when not read"""
    during = [x for x in during if x is not None]
    return max(0, round(max(during) - before)) if before is not None and during else None


def _usage(inventory, device):
    from hw_ai_probe import usage
    return usage.sample(inventory, device)


class Watch:
    """the peaks of one run. Created before the program starts, because the memory of the chip already in use is not of the run"""
    def __init__(self, inventory, device=None, tree_fn=None, usage_fn=None, memory_every_s=MEMORY_EVERY_S, usage_every_s=USAGE_EVERY_S):
        self.device, self._tree = device, tree_fn or processes.tree_memory_mb
        self._usage = (lambda: usage_fn(inventory)) if usage_fn else lambda: _usage(inventory, device)
        self._target, self._ram, self._chip, self._lock = None, None, None, threading.Lock()
        try: self._before = device_used_mb(self._usage(), device) if device else None
        except Exception: self._before = None                       # noqa: BLE001 — a sensor that fails never stops the program
        self._samplers = [Sampler(self._read_ram, memory_every_s)] + ([Sampler(self._read_chip, usage_every_s)] if self._before is not None else [])
        self._started = False

    def follow(self, pid, since=None, own=False):
        """follows this process and its children from now on, and forgets the RAM of the one followed until now. since: when it started (see
        processes.tree); own: it was already working before the run, so the peak it brings counts only if it grows"""
        try: had = (self._tree(pid, since) or (0, 0))[1] if own else 0
        except Exception: had = 0                                   # noqa: BLE001
        with self._lock: self._target, self._ram = (pid, since, had), None
        if not self._started:
            self._started = True
            for x in self._samplers: x.start()

    def _read_ram(self):
        target = self._target; pid, since, had = target
        reading = self._tree(pid, since)
        if not reading: return
        mb = process_peak_mb([reading], had)
        with self._lock:                                            # a reading of the process followed before does not count for this one
            if self._target is target: self._ram = max(mb, self._ram or 0)

    def _read_chip(self):
        used = device_used_mb(self._usage(), self.device)
        if used is not None: self._chip = max(used, self._chip or 0)

    def peaks(self):
        """{'process_memory_mb', 'device_memory_mb'} so far, in MB, without the one that was not read"""
        found = {'process_memory_mb': self._ram, 'device_memory_mb': growth_mb(self._before, [self._chip])}
        return {k: v for k, v in found.items() if v is not None}

    def stop(self):
        """the end of the run: one last reading of the RAM (a program that already ended has none) and no more"""
        if not self._started: return
        self._started = False
        for x in self._samplers: x.end()                            # all at once: a slow one does not make the other go on
        for x in self._samplers: x.stop()
        try: self._read_ram()
        except Exception: pass                                      # noqa: BLE001


def watcher(inventory, **options):
    """what sentinel.Run and watch_process take as memory: a function that, given the device of the run, creates its Watch.
    inventory: one already collected (inventory.collect()); options: those of Watch"""
    return lambda device=None: Watch(inventory, device, **options)
