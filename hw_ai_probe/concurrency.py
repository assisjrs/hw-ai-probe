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
USEFUL_SHARE = 0.9               # the fewest copies that reach this share of the best throughput
EMPTY = {'max_copy_count': None, 'useful_copy_count': None, 'single_throughput_tops': None, 'best_throughput_tops': None, 'copy_memory_mb': None}


def _chip_memory(d, backend, target, available_mb):
    """a function that reads the memory in use on the chip in MB (its own memory, or the RAM of a chip that shares it); it may give None"""
    if ai.uses_ram(d):                                                    # only the difference between two readings counts
        def ram():
            free = available_mb(); return None if free is None else -free
        return ram
    return lambda: next((r['memory_used_mb'] for r in gpu_usage.read_devices(lambda b: b == backend)
                         if r['index'] == target), None)


def _level(cmd, copies, seconds, used_mb, available_mb, job=chips.Job):
    """'copies' jobs together: (the test row, the MB of chip memory and of RAM they took when all were ready)"""
    row = {'copy_count': copies, 'throughput_tops': None, 'slowest_copy_tops': None, 'fastest_copy_tops': None, 'latency_ms': None,
           'longest_run_ms': None, 'memory_used_mb': None, 'checked': False, 'problem': None}
    before, ram_before = used_mb(), available_mb(); jobs, ram = [], None
    try:
        for _ in range(copies): jobs.append(job(cmd))
        deadline = time.perf_counter() + SETUP_LIMIT_S
        ready = [j.answer(deadline) for j in jobs]
        failed = [a for a in ready if not a.get('ready')]
        if failed:
            row['problem'] = f"{len(failed)} of {copies} did not start: {failed[0].get('problem') or 'no answer'}"; return row, ram
        now, ram_now = used_mb(), available_mb()
        if None not in (before, now): row['memory_used_mb'] = max(0, now - before)
        if None not in (ram_before, ram_now): ram = max(0, ram_before - ram_now)
        for j in jobs: j.start()
        deadline = time.perf_counter() + seconds + FINISH_LIMIT_S
        done = [j.answer(deadline) for j in jobs]
    finally:
        for j in jobs: j.close()
    failed = [a for a in done if not a.get('checked')]
    if failed: row['problem'] = f"{len(failed)} of {copies} failed: {failed[0].get('problem') or 'no answer'}"; return row, ram
    tops = [a['throughput_tops'] for a in done]
    row.update(throughput_tops=round(sum(tops), 3), slowest_copy_tops=min(tops), fastest_copy_tops=max(tops), checked=True,
               latency_ms=sorted(a['latency_ms'] for a in done)[copies // 2], longest_run_ms=max(a['longest_run_ms'] for a in done))
    return row, ram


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


def _measure_chip(ctx, d, plugins, backends, copies, seconds, memory_mb, job, available_mb):
    def run(cmd, backend, target):
        used, tests, stopped, copy_ram = _chip_memory(d, backend, target, available_mb), [], None, None
        for n in range(1, copies + 1):
            free = available_mb()
            if copy_ram and free is not None and n * copy_ram + ai.MEMORY_HEADROOM_MB > free:      # ADR-0014: never past the free RAM
                stopped = f'stopped before {n} copies: they need about {n * copy_ram} MB of RAM and {free} MB are free'; break
            row, ram = _level(cmd, n, seconds, used, available_mb, job); tests.append(row)
            if n == 1: copy_ram = ram
            if row['problem']: break                                       # past the limit: more copies add nothing
        return {**_summary(tests, copies, stopped), 'tests': tests}
    return chips.on_a_runtime(ctx, d, 'load', plugins, backends, [str(seconds), str(memory_mb)], run)


def measure(inv, ctx, devices=None, copies=DEFAULT_COPIES, seconds=SECONDS_PER_LEVEL, memory_mb=0, backends=None, plugins=None,
            job=chips.Job, available_mb=usage.memory_available_mb, **conditions):
    """1 to 'copies' jobs together on each chip, 'seconds' per level; memory_mb: what each copy keeps in use on the chip (0: the
    matrices of the job alone), to answer whether that many jobs of that size fit together"""
    plugins = plugins if plugins is not None else chips.job_plugins('load')
    chips.check_backends(inv, devices, plugins, backends)
    return chips.run('concurrency', inv, lambda d: _measure_chip(ctx, d, plugins, backends, copies, seconds, memory_mb, job, available_mb),
                     EMPTY, devices, **conditions)
