"""Image work without AI on each chip (run benchmark image): blur, sharpen, resize, vignette and all of them in a row on a 1080p frame,
counting the way of the frame to the chip and back; each result is compared with the same math on the CPU (ADR-0028)."""
from hw_ai_probe import ai, chips

TIME_LIMIT_S = 300
CHAIN = 'all in a row'           # the test that becomes the row of the chip
EMPTY = {'image_fps': None, 'latency_ms': None}


def summary(m):
    if m.get('problem'): return m
    tests = m.get('tests') or []; chain = next((t for t in tests if t['test'] == CHAIN and t['checked']), {})
    wrong = [t['test'] for t in tests if not t['checked']]
    return {'image_fps': chain.get('image_fps'), 'latency_ms': chain.get('latency_ms'), 'tests': tests, 'checked': bool(tests) and not wrong,
            'check': m.get('check')}


def measure(inv, ctx, devices=None, seconds=ai.SECONDS_PER_MEASURE, backends=None, plugins=None, **conditions):
    plugins = plugins if plugins is not None else chips.job_plugins('image')
    chips.check_backends(inv, devices, plugins, backends)
    def chip(d):
        return chips.on_a_runtime(ctx, d, 'image', plugins, backends, [str(seconds), str(ai.measure_limit_s(TIME_LIMIT_S))],
                                  lambda cmd, backend, target: summary(chips.run_job(ctx, cmd, TIME_LIMIT_S, 'image')))
    return chips.run('image', inv, chip, EMPTY, devices, **conditions)
