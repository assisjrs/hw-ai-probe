"""run benchmark concurrency with fake jobs: when it stops, what it adds up and what it says."""
import sys, time

from chip_fakes import INV, QUIET, plugin
from hw_ai_probe import chips, concurrency, contract

GOOD = {'throughput_tops': 1.0, 'latency_ms': 10.0, 'longest_run_ms': 20.0, 'checked': True}


class FakeJob:
    """a copy that answers ready and then its result; 'plan' says what the copies of each level do: {copies: (answers of ready, of the end)}"""
    plan, opened, closed = {}, [], 0

    def __init__(self, cmd): self.n = len(FakeJob.opened); FakeJob.opened.append(cmd); self.started = False
    def answer(self, deadline):
        level, k = self._level()
        return FakeJob.plan.get(level, lambda k, started: GOOD if started else {'ready': True})(k, self.started)
    def _level(self):
        n, level = self.n, 1
        while n >= level: n -= level; level += 1
        return level, n
    def start(self): self.started = True
    def close(self): FakeJob.closed += 1


def measure(plan=None, **kw):
    FakeJob.plan, FakeJob.opened, FakeJob.closed = plan or {}, [], 0
    r = concurrency.measure(INV, None, ['gpu.0'], plugins=plugin(), job=FakeJob, **{'available_mb': lambda: 30000, **QUIET, **kw})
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


def test_the_options_reach_the_job():
    measure(copies=1, seconds=1.5, memory_mb=2000)
    assert FakeJob.opened == [['run', '0', '1.5', '2000']]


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
