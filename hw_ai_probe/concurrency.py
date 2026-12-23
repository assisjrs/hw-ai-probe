"""How many jobs a chip takes at the same time (run benchmark concurrency): 1, 2, 3… copies of one synthetic job, each in a process of
its own, all started together. It gives the throughput they add up to, how evenly the chip is divided, how long one run may wait
and the memory of each copy; every copy checks its numbers at the start and at the end (ADR-0026).
It measures, it does not decide: how many jobs to put on a chip is up to the program that uses the library."""
import time

from hw_ai_probe import ai, chips, gpu_usage, usage

DEFAULT_COPIES = 4
SECONDS_PER_LEVEL = 3.0          # how long the copies of each level run together
SETUP_LIMIT_S = 300              # a copy that is not ready by then failed (NPU compilation is the slow case)
FINISH_LIMIT_S = 120             # past the measured seconds: the last run and the final check
FILL_STEPS = 12                  # how many times the first copy is asked for more pieces to reach --memory-mb (doubling: 4096 pieces)
USEFUL_SHARE = 0.9               # the fewest copies that reach this share of the best throughput
EMPTY = {'max_copy_count': None, 'useful_copy_count': None, 'single_throughput_tops': None, 'best_throughput_tops': None, 'copy_memory_mb': None}


class _Memory:
    """the memory the copies take on a chip, in MB: its own memory, or the system RAM on a chip that shares it. Only the difference
    between two readings counts, and on the RAM it is at least what the processes of the copies hold: the free RAM of the system
    moves with everything else that runs"""
    def __init__(self, d, backend, target, available_mb):
        self.shares_ram, self.backend, self.target, self.available_mb = ai.uses_ram(d), backend, target, available_mb

    def used(self):
        """the reading now, or None"""
        if self.shares_ram:
            free = self.available_mb(); return None if free is None else -free
        return next((r['memory_used_mb'] for r in gpu_usage.read_devices(lambda b: b == self.backend) if r['index'] == self.target), None)

    def taken(self, before, jobs):
        """what these copies took since the reading 'before', or None when nothing says"""
        now = self.used(); grown = max(0, now - before) if None not in (before, now) else None
        return at_least_the_processes(grown, jobs) if self.shares_ram else grown


def at_least_the_processes(mb, jobs):
    """a RAM reading of some copies, never below what their own processes hold; None when neither is known"""
    held = [m for m in (j.memory_mb() for j in jobs) if m is not None]
    return max(mb or 0, round(sum(held))) if held else mb


def _fall(before, now):
    """how much a free amount went down between two readings; None when one is not known"""
    return max(0, before - now) if None not in (before, now) else None


def _too_much(n, took, free):
    """why n copies do not start, or None: what one copy takes of the RAM and of the commit, n times, is past what is free (ADR-0014, ADR-0033).
    Each has its own count: a runtime reserves much more than it uses"""
    for what, one, left in zip(('RAM', 'commit (memory the system promises to programs)'), took, free):
        if one and left is not None and n * one + ai.MEMORY_HEADROOM_MB > left:
            return f'about {n * one} MB of {what} are needed and {left} MB are free'
    return None


def _fill(job, ready, memory_mb, taken, deadline):
    """asks the first copy for more pieces until it keeps memory_mb, as taken() reads it; returns its last answer (a problem when it
    could not keep them). Each step at most doubles the pieces and reads again: what a piece takes is not the same from the first
    to the last (a cache that is reused, a reading that moves). A piece takes at least its own size, so the pieces never pass
    memory_mb / piece_mb, whatever the reading says; where nothing reads the memory, that size is what counts"""
    most, last = max(1, -(-memory_mb // ready['piece_mb'])), None
    for _ in range(FILL_STEPS):
        pieces, now = ready['pieces'], taken()
        if now is None: more = most - pieces
        elif now >= memory_mb: break
        else:
            each = (now - last[1]) / (pieces - last[0]) if last and pieces > last[0] and now > last[1] else None
            more, last = (min(pieces, -(-(memory_mb - now) // each)) if each else pieces), (pieces, now)
        more = min(int(more), most - pieces)
        if more <= 0: break
        job.add(more); ready = job.answer(deadline)
        if not ready.get('ready') or now is None: break
    return ready


def _level(cmd, copies, seconds, memory, available_mb, commit_mb, job=chips.Job, memory_mb=0, pieces=None):
    """'copies' jobs together: (the test row, the MB of RAM and of commit they took when all were ready, the pieces each one keeps). pieces: how
    many each copy starts with; None for the first copy, which finds how many keep memory_mb"""
    row = {'copy_count': copies, 'throughput_tops': None, 'slowest_copy_tops': None, 'fastest_copy_tops': None, 'latency_ms': None,
           'longest_run_ms': None, 'memory_used_mb': None, 'checked': False, 'problem': None}
    before, ram_before, commit_before = memory.used(), available_mb(), commit_mb(); jobs, took = [], (None, None)
    try:
        for _ in range(copies): jobs.append(job([*cmd, str(pieces or 1)]))
        deadline = time.perf_counter() + SETUP_LIMIT_S
        ready = [j.answer(deadline) for j in jobs]
        if pieces is None and memory_mb and ready[0].get('ready'):
            ready[0] = _fill(jobs[0], ready[0], memory_mb, lambda: memory.taken(before, jobs), deadline)
        failed = [a for a in ready if not a.get('ready')]
        if failed:
            row['problem'] = f"{len(failed)} of {copies} did not start: {failed[0].get('problem') or 'no answer'}"; return row, took, pieces
        pieces = ready[0]['pieces']; row['memory_used_mb'] = memory.taken(before, jobs); ram_now, commit_now = available_mb(), commit_mb()
        took = at_least_the_processes(_fall(ram_before, ram_now), jobs), _fall(commit_before, commit_now)
        for j in jobs: j.start()
        deadline = time.perf_counter() + seconds + FINISH_LIMIT_S
        done = [j.answer(deadline) for j in jobs]
    finally:
        for j in jobs: j.close()
    failed = [a for a in done if not a.get('checked')]
    if failed: row['problem'] = f"{len(failed)} of {copies} failed: {failed[0].get('problem') or 'no answer'}"; return row, took, pieces
    tops = [a['throughput_tops'] for a in done]
    row.update(throughput_tops=round(sum(tops), 3), slowest_copy_tops=min(tops), fastest_copy_tops=max(tops), checked=True,
               latency_ms=sorted(a['latency_ms'] for a in done)[copies // 2], longest_run_ms=max(a['longest_run_ms'] for a in done))
    return row, took, pieces


def _summary(tests, copies, stopped):
    """the row of the chip from its levels"""
    good = [t for t in tests if t['checked']]
    if not good: return {'problem': f"one copy alone failed: {tests[0]['problem']}", 'hint': 'try again with the chip idle; if it repeats, update '
                         'the device driver and the runtime'}
    best = max(t['throughput_tops'] for t in good); first = good[0]
    if tests[-1]['problem']: end = f"with {tests[-1]['copy_count']} copies, {tests[-1]['problem']}"
    else: end = stopped or f'no limit found up to {copies} copies'
    return {'max_copy_count': good[-1]['copy_count'], 'single_throughput_tops': first['throughput_tops'], 'best_throughput_tops': best,
            'useful_copy_count': min(t['copy_count'] for t in good if t['throughput_tops'] >= USEFUL_SHARE * best),
            'copy_memory_mb': first['memory_used_mb'], 'checked': True,
            'check': f'every copy matched its reference at the start and at the end; {end}'}


def _measure_chip(ctx, d, plugins, backends, copies, seconds, memory_mb, job, available_mb, commit_mb):
    def run(cmd, backend, target):
        memory, tests, stopped, took, pieces = _Memory(d, backend, target, available_mb), [], None, (None, None), None
        if memory.shares_ram: took = (memory_mb, memory_mb)                    # before the first copy, only what was asked for is known
        for n in range(1, copies + 1):
            short = _too_much(n, took, (available_mb(), commit_mb()))
            if short and n == 1: return {'problem': f'not enough free memory for one copy: {short}', 'hint': 'close programs to free memory, or use a smaller --memory-mb', 'tests': []}
            if short: stopped = f'stopped before {n} copies: {short}'; break
            row, together, pieces = _level(cmd, n, seconds, memory, available_mb, commit_mb, job, memory_mb, pieces); tests.append(row)
            if n == 1: took = together
            if row['problem']: break                                       # past the limit: more copies add nothing
        return {**_summary(tests, copies, stopped), 'tests': tests}
    return chips.on_a_runtime(ctx, d, 'load', plugins, backends, [str(seconds)], run)


def measure(inv, ctx, devices=None, copies=DEFAULT_COPIES, seconds=SECONDS_PER_LEVEL, memory_mb=0, backends=None, plugins=None,
            job=chips.Job, available_mb=usage.memory_available_mb, commit_mb=lambda: usage.system_memory()['commit_available_mb'], **conditions):
    """1 to 'copies' jobs together on each chip, 'seconds' per level; memory_mb: what each copy keeps in use on the chip, with what
    its runtime takes (0: the matrices of the job alone), to answer whether that many jobs of that size fit together"""
    plugins = plugins if plugins is not None else chips.job_plugins('load')
    chips.check_backends(inv, devices, plugins, backends)
    return chips.run('concurrency', inv, lambda d: _measure_chip(ctx, d, plugins, backends, copies, seconds, memory_mb, job, available_mb, commit_mb),
                     EMPTY, devices, **conditions)
