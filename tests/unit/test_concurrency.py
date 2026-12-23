"""run benchmark concurrency with fake jobs: when it stops, what it adds up and what it says."""
import platform, subprocess, sys, time

import pytest

from chip_fakes import INV, QUIET, plugin
from hw_ai_probe import chips, concurrency, contract

GOOD = {'throughput_tops': 1.0, 'latency_ms': 10.0, 'longest_run_ms': 20.0, 'checked': True}


class FakeJob:
    """a copy that answers ready and then its result; 'plan' says what the copies of each level do: {copies: (answers of ready, of the end)}.
    It keeps 'pieces' pieces (the last argument of its command, and what it is told to add); 'process_mb' is the RAM its process shows"""
    plan, opened, closed, alive, added, process_mb, PIECE_MB = {}, [], 0, [], [], None, 16

    def __init__(self, cmd):
        self.n = len(FakeJob.opened); FakeJob.opened.append(cmd); self.started = False; self.pieces = int(cmd[-1]); FakeJob.alive.append(self)
    def answer(self, deadline):
        level, k = self._level()
        a = FakeJob.plan.get(level, lambda k, started: GOOD if started else {'ready': True})(k, self.started)
        return {**a, 'pieces': self.pieces, 'piece_mb': FakeJob.PIECE_MB} if a.get('ready') else a
    def _level(self):
        n, level = self.n, 1
        while n >= level: n -= level; level += 1
        return level, n
    def add(self, count): self.pieces += count; FakeJob.added.append(count)
    def memory_mb(self): return FakeJob.process_mb
    def start(self): self.started = True
    def close(self): FakeJob.closed += 1; FakeJob.alive.remove(self)


def free_ram(base_mb=100, piece_mb=50, total=30000):
    """the free RAM of a machine where each copy alive takes base_mb and piece_mb for each piece it keeps"""
    return lambda: total - sum(base_mb + piece_mb * j.pieces for j in FakeJob.alive)


def measure(plan=None, device='gpu.0', process_mb=None, **kw):
    FakeJob.plan, FakeJob.opened, FakeJob.closed, FakeJob.alive, FakeJob.added, FakeJob.process_mb = plan or {}, [], 0, [], [], process_mb
    r = concurrency.measure(INV, None, [device], plugins=plugin(), job=FakeJob, **{'available_mb': lambda: 30000, 'commit_mb': lambda: None, **QUIET, **kw})
    assert contract.validate(r, 'run benchmark concurrency') == []
    assert FakeJob.closed == len(FakeJob.opened)                          # no copy is left running, whatever happened
    return r, r['devices'][0]


def test_the_copies_add_up_and_the_useful_count_is_the_smallest_near_the_best():
    """4 copies share what 2 already reach: reporting 4 would say that more jobs help"""
    share = {1: 1.0, 2: 0.95, 3: 0.65, 4: 0.5}
    r, row = measure({n: (lambda k, s, v=v: {**GOOD, 'throughput_tops': v, 'longest_run_ms': 20.0 + k} if s else {'ready': True}) for n, v in share.items()})
    assert (row['single_throughput_tops'], row['best_throughput_tops']) == (1.0, 2.0)
    assert (row['max_copy_count'], row['useful_copy_count']) == (4, 2) and row['checked'] and r['checked']
    assert [t['copy_count'] for t in r['tests']] == [1, 2, 3, 4] and r['tests'][3]['longest_run_ms'] == 23.0
    assert 'no limit found up to 4' in row['check'] and row['peak_temperature_c'] == 61.0


def test_a_copy_that_gives_a_wrong_result_is_the_limit():
    """two jobs that run together but corrupt each other's data must not count as fitting"""
    r, row = measure({2: lambda k, s: ({'problem': 'the result changed under load'} if k else GOOD) if s else {'ready': True}})
    assert row['max_copy_count'] == 1 and row['checked'] and 'with 2 copies, 1 of 2 failed: the result changed under load' in row['check']
    assert len(r['tests']) == 2 and not r['tests'][1]['checked'] and r['tests'][1]['throughput_tops'] is None


def test_a_copy_that_does_not_fit_is_the_limit():
    r, row = measure({3: lambda k, s: {'problem': 'CUDA out of memory'} if k == 2 else {'ready': True} if not s else GOOD})
    assert row['max_copy_count'] == 2 and '1 of 3 did not start: CUDA out of memory' in row['check']


def test_one_copy_alone_that_fails_is_a_problem_and_not_checked():
    r, row = measure({1: lambda k, s: {'problem': 'boom'}})
    assert not r['checked'] and not row['checked'] and 'boom' in row['problem'] and row['hint'] and row['max_copy_count'] is None


def test_it_stops_before_the_copies_take_the_free_ram():
    """each process of a runtime takes gigabytes of RAM: 4 of them in a machine with little free would send it into swap (ADR-0014)"""
    readings = iter([10000, 10000, 4000, 10000] + [10000] * 20)              # one copy takes 6000 MB
    r, row = measure(available_mb=lambda: next(readings))
    assert row['max_copy_count'] == 1 and len(r['tests']) == 1 and 'stopped before 2 copies' in row['check'], row['check']


def test_it_stops_before_the_copies_take_what_the_system_can_still_promise():
    """a runtime reserves much more than it uses: with RAM to spare, the next copy would fail, or make another program fail"""
    readings = iter([20000, 20000, 9000, 9000])                              # one copy takes 11000 MB of commit and 100 MB of RAM
    r, row = measure(device='gpu.1', available_mb=free_ram(base_mb=100), commit_mb=lambda: next(readings))
    assert row['max_copy_count'] == 1 and len(r['tests']) == 1 and 'stopped before 2 copies' in row['check'] and 'commit' in row['check'], row['check']
    assert row['copy_memory_mb'] < 200                                         # the memory of a copy is still the RAM it takes


@pytest.mark.parametrize('short', [{'available_mb': lambda: 500}, {'commit_mb': lambda: 500}])
def test_the_first_copy_does_not_start_when_the_memory_asked_for_is_not_there(short):
    """--memory-mb 3000 with 500 MB free: the first copy filled the memory of the machine before anything was compared"""
    r, row = measure(device='gpu.1', memory_mb=3000, **short)
    assert FakeJob.opened == [] and not row['checked'] and '3000 MB' in row['problem'] and '500 MB' in row['problem'] and row['hint']
    assert measure(device='gpu.0', memory_mb=3000, copies=1, **short)[1]['checked']            # the memory of a card is not the RAM


def test_the_options_reach_the_job():
    measure(copies=1, seconds=1.5)
    assert FakeJob.opened == [['run', '0', '1.5', '1']] and FakeJob.added == []      # without --memory-mb: the matrices of the job alone


# ---------------- the memory each copy keeps ----------------
def test_each_copy_keeps_the_memory_asked_for_whatever_the_runtime_keeps_of_it():
    """a runtime keeps each matrix about three times (50 MB for 16 MB of numbers): counted by the size of the numbers, 500 MB asked for
    took 1552 MB on an integrated GPU and 1939 MB on an NPU"""
    r, row = measure(device='gpu.1', copies=2, memory_mb=500, available_mb=free_ram(base_mb=100, piece_mb=50))
    assert 500 <= row['copy_memory_mb'] < 550, row
    assert [c[-1] for c in FakeJob.opened] == ['1', '8', '8']                 # the first copy finds how many pieces; the others start with them
    assert sum(FakeJob.added) == 7 and len(FakeJob.added) <= 4                # asked for in a few steps, not one piece at a time
    assert [t['memory_used_mb'] for t in r['tests']] == [500, 1000] and r['checked']


def test_a_first_piece_that_takes_less_than_the_others_does_not_send_it_far_past_what_was_asked():
    """the second pair on a card reused what the first left in the cache (32 MB, then 64 MB each): one step from that first slope
    kept 679 MB for 500 asked. The reading is taken again before going far"""
    taken = lambda: 30000 - sum(278 + 32 * (min(j.pieces, 2) - 1) + 64 * max(0, j.pieces - 2) for j in FakeJob.alive)
    FakeJob.PIECE_MB = 64
    try: r, row = measure(device='gpu.1', copies=1, memory_mb=500, available_mb=taken)
    finally: FakeJob.PIECE_MB = 16
    assert 500 <= row['copy_memory_mb'] < 500 + 64, row


def test_a_chip_whose_memory_is_not_read_counts_the_size_of_the_pieces():
    r, row = measure(device='gpu.0', copies=2, memory_mb=100)                  # gpu.0: a card nothing here reads
    assert [c[-1] for c in FakeJob.opened] == ['1', '7', '7'] and row['copy_memory_mb'] is None and r['checked']


def test_a_reading_that_does_not_grow_never_asks_for_more_than_the_size_of_the_pieces():
    """a piece takes at least its own size: past memory_mb / piece size the reading is wrong, and going on would fill the machine"""
    r, row = measure(device='gpu.1', copies=1, memory_mb=100, available_mb=lambda: 30000)
    assert FakeJob.alive == [] and sum(FakeJob.added) == 6 and r['checked']


def test_a_copy_that_cannot_keep_the_memory_is_the_limit():
    r, row = measure({1: lambda k, s: {'problem': 'out of memory'} if FakeJob.added else {'ready': True}}, device='gpu.1', memory_mb=500,
                     available_mb=free_ram())
    assert not r['checked'] and 'out of memory' in row['problem']


def test_the_memory_of_a_copy_is_at_least_what_its_process_holds():
    """the free RAM of the system moves with everything else that runs: one copy on a CPU came out with 0 MB"""
    readings = iter([10000, 10000, 10050] + [10000] * 20)                      # the free RAM went up while the copy got ready
    r, row = measure(device='cpu.0', copies=1, process_mb=230.4, available_mb=lambda: next(readings))
    assert row['copy_memory_mb'] == 230 and r['tests'][0]['memory_used_mb'] == 230


def test_the_latency_is_the_one_of_the_middle_copy():
    latencies = (30.0, 10.0, 20.0)
    r, row = measure({3: lambda k, s: {**GOOD, 'latency_ms': latencies[k]} if s else {'ready': True}}, copies=3)
    assert r['tests'][2]['latency_ms'] == 20.0


def test_the_heat_of_the_cpu_is_told_beside_the_one_of_the_chip():
    r, row = measure(copies=1)
    assert (row['peak_temperature_c'], row['peak_cpu_temperature_c']) == (61.0, 50.0)


def test_the_runtime_asked_for_is_the_one_that_measures():
    """a card with two runtimes and --backend with the second: measured by the first, the numbers would carry the wrong name"""
    card = {**INV['devices'][1], 'backends': [{'name': 'fake', 'index': 0}, {'name': 'other', 'index': 0}]}
    r = concurrency.measure({**INV, 'devices': [card]}, None, copies=1, backends=['other'], plugins={**plugin(), 'other': plugin()['fake']}, job=FakeJob,
                            available_mb=lambda: 30000, commit_mb=lambda: None, **QUIET)
    assert [d['backend'] for d in r['devices']] == ['other']


def test_a_chip_without_a_runtime_says_what_to_do():
    r = concurrency.measure(INV, None, ['gpu.0'], plugins=plugin(lambda *a: None), job=FakeJob, **QUIET)
    row = r['devices'][0]
    assert row['problem'] and row['backend'] is None and not r['checked'] and contract.validate(r, 'run benchmark concurrency') == []


# ---------------- the process of a job, for real ----------------
def _job(code): return chips.Job([sys.executable, '-u', '-c', code])


def test_a_job_waits_for_its_start_and_answers_twice():
    j = _job("import json;print('a warning');print(json.dumps({'ready':True}));input();print(json.dumps({'checked':True}))")
    try:
        limit = time.perf_counter() + 30
        assert j.answer(limit) == {'ready': True}
        assert 'in time' in j.answer(time.perf_counter() + 0.3)['problem']      # it has not started yet
        j.start(); assert j.answer(limit) == {'checked': True}
    finally: j.close()
    assert j.process.returncode == 0


def test_a_job_that_crashes_gives_its_exit_code():
    j = _job('import os; os._exit(7)')
    try: assert 'exit code 7' in j.answer(time.perf_counter() + 30)['problem']
    finally: j.close()


def test_a_job_that_does_not_end_is_stopped(monkeypatch):
    """left alive, it would hold the memory of the chip during the next measure"""
    j = _job('import time; time.sleep(20)'); wait, kill, stopped = j.process.wait, j.process.kill, []
    def impatient(timeout=None):                                            # the 10 s it waits for a job to end by itself, already past
        if timeout is not None: raise subprocess.TimeoutExpired('job', timeout)
        return wait()
    monkeypatch.setattr(j.process, 'wait', impatient); monkeypatch.setattr(j.process, 'kill', lambda: (stopped.append(True), kill()))
    j.close()
    assert stopped and j.process.poll() is not None


OPENS_ANOTHER = """
import subprocess, sys
held = "b = bytearray(120 * 2 ** 20); b[::4096] = b'x' * len(b[::4096]); print('held', flush=True); input()"
p = subprocess.Popen([sys.executable, '-c', held], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdout.readline(); print('{"ready": true}', flush=True)
input(); p.stdin.close(); p.wait()
"""


@pytest.mark.skipif(platform.system() == 'Darwin', reason='the memory of a process is not read on macOS')
def test_the_memory_of_a_job_counts_the_processes_it_opens():
    """the Python of an environment may be a launcher that opens the real one: its own few MB said nothing about the copy"""
    j = _job(OPENS_ANOTHER)
    try:
        assert j.answer(time.perf_counter() + 60) == {'ready': True}
        assert j.memory_mb() > 120
    finally: j.start(); j.close()
