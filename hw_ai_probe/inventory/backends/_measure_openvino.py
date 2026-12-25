"""Runs in the Python that has OpenVINO: the measured AI capability of one of its devices (CPU, GPU.n, NPU).
  python -I _measure_openvino.py <device> <seconds> [<sizes MB,…> [<time limit s>]]  →  the last line is a JSON
Compute: a few FORMATS (square matmul, LLM prefill matmul, 3×3 convolution) in fp16 and in int8 (symmetric FakeQuantize,
the pattern OpenVINO recognizes as int8), with the data already on the chip (the input is a scalar: no host copy in between); each
format is checked against NumPy by the maximum and by the sum of each row/channel (bringing back the whole result would measure the
copy; the sum catches the spread-out error the maximum does not see); the best format that checked counts (each chip has its own
best format: a measured integrated GPU gave ~4× more on int8 convolution than on matmul 4096). An int8 that overflows with an f16
output is redone with an f32 output.
Bandwidth: matrix × vector (reads the whole matrix on each inference, like an LLM generating text), checked against NumPy.
Also: the process time to the first checked result (startup_s), the compile time (compile_s) and the release time (release_s)."""
import time
T0 = time.perf_counter()
import gc, json, math, os, sys

import numpy as np
import openvino as ov
from openvino import opset13 as op

FORMATS = (('matmul 4096', ('mm', 4096, 4096, 4096)), ('matmul 512x4096 (LLM prefill)', ('mm', 512, 4096, 4096)),
            ('conv3x3 512ch 28x28', ('conv', 512, 28)), ('attention 32 heads x 512 x 128 (transformer)', ('attn', 32, 512, 128)))
FP16_ONLY = ('attn',)            # attention is measured in fp16 (int8 attention is not the common use)
INT4_K = 16384                 # matrix × vector with int4 weights, like an LLM generating each token; the rows come from the size
INT4_BLOCKS = 16               # the int4 weights and their NumPy reference are built in this many blocks of rows: the whole matrix in
                               # int8 or float32 never sits in RAM (it took ~20x the weights: 1024 MB of weights passed 13 GB)
INT4_RAM_FACTOR = 2            # a compiled model that takes more RAM than this many times the int4 weights holds them unpacked (bf16
                               # is 4x, fp32 8x), even when it shows them in i4: its bandwidth is not half a byte per weight (ADR-0036)
# the bandwidth: several sizes the library picks above twice the cache, and the best counts (on the integrated GPU, the runtime
# switches path with giant weights and the 'bandwidth' drops because of software — in one measurement, 128 MB → 45 GB/s and
# 512 MB → 7 GB/s —, so a single size will not do)
TOPS_DECIMALS = 2            # the same in every measuring script: a slow test (0.03 TOPS) is not shown as 0.0


def _tops(ops_per_s):
    """TOPS with TOPS_DECIMALS decimals; below that, two significant digits (0.0034 TOPS, a very slow chip, is not shown as 0.0)"""
    tops = ops_per_s / 1e12
    return round(tops, max(TOPS_DECIMALS, 1 - math.floor(math.log10(tops)))) if tops > 0 else 0.0
ACTIVATION_LIMIT = 5.0
TOLERANCE = {'fp16': 0.02, 'int8': 0.05, 'bandwidth': 0.02}
F32_OUTPUT = {'INFERENCE_PRECISION_HINT': 'f32'}


def _c(v): return op.constant(np.array(v, dtype=np.float32))


def _fq(x, lo, hi, levels=256): return op.fake_quantize(x, _c(lo), _c(hi), _c(lo), _c(hi), levels)


def _error(y, ref):
    y = np.asarray(y, dtype=np.float64).ravel(); ref = np.asarray(ref, dtype=np.float64).ravel()
    if not np.all(np.isfinite(y)): return float('inf')
    return float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-12))


def _reason(e, size=100):
    """what happened, in one line: OpenVINO starts its errors with the places in its source the exception went by"""
    lines = [line.strip() for line in str(e).splitlines() if line.strip()]
    return next((line for line in lines if not line.startswith('Exception from ')), lines[0] if lines else type(e).__name__)[:size]


def _precision(cm):
    """the precision the model was compiled for (the hint), named like _execution (fp16, not OpenVINO's f16); None if unknown"""
    try: p = cm.get_property('INFERENCE_PRECISION_HINT').get_type_name().lower()
    except Exception: return None                                           # noqa: BLE001
    return RUN_PRECISIONS.get(p, p)


CALCULATION = ('fullyconnected', 'fully_connected', 'matmul', 'convolution', 'gemm', 'scaled_dot_product_attention',
           'scaleddotproductattention', 'sdpa')   # compared in lowercase
RUN_PRECISIONS = {'i8': 'int8', 'u8': 'int8', 'f16': 'fp16', 'f32': 'fp32', 'bf16': 'bf16', 'i4': 'int4', 'u4': 'int4'}


def _execution(cm):
    """the precision in which the main computation (matmul or convolution) actually runs, read from the compiled model
    (runtimePrecision); None when the runtime does not open the compiled model (the NPU)"""
    try:
        for op in cm.get_runtime_model().get_ordered_ops():
            info = op.get_rt_info()
            if 'layerType' in info and info['layerType'].astype(str).lower() in CALCULATION and 'runtimePrecision' in info:
                p = info['runtimePrecision'].astype(str).lower(); return RUN_PRECISIONS.get(p, p)
    except Exception: return None                                           # noqa: BLE001
    return None


def _int4_weights(cm):
    """did the weights stay int4 in the compiled model? True (a constant or computation in i4/u4, as on the CPU), False (the
    constants show up and none is int4: the runtime unpacked them, the bandwidth would not be half a byte per weight), None (the runtime
    does not show the constants, like the GPU, or does not open the compiled model, like the NPU)"""
    try: ops = list(cm.get_runtime_model().get_ordered_ops())
    except Exception: return None                                           # noqa: BLE001
    constants = 0
    for o in ops:
        info = o.get_rt_info()
        kind = info['layerType'].astype(str).lower() if 'layerType' in info else ''
        if 'runtimePrecision' in info and info['runtimePrecision'].astype(str).lower() in ('i4', 'u4'): return True
        constants += kind in ('const', 'constant')
    return False if constants else None


def _rss_mb():
    """the RAM this process holds now (resident set on Linux, working set on Windows), in MB; None where it cannot be read"""
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):                               # PROCESS_MEMORY_COUNTERS
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                    'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
            counters = Counters(); counters.cb = ctypes.sizeof(counters)
            current = ctypes.windll.kernel32.GetCurrentProcess; current.restype = wintypes.HANDLE
            read = ctypes.windll.psapi.GetProcessMemoryInfo
            read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD); read.restype = wintypes.BOOL
            return counters.WorkingSetSize // 2 ** 20 if read(current(), ctypes.byref(counters), counters.cb) else None
        with open('/proc/self/statm') as f: return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') // 2 ** 20
    except Exception: return None                                           # noqa: BLE001 — another system: not known


TIME_WINDOWS = 3                   # the time of each test in 3 windows; the median counts (ADR-0006)
DEADLINE = None                    # past this time (perf_counter) no test starts; main sets it from the limit the plugin gives
BUDGET_S = None
SLOW_RUN_FACTOR = 5                # a run longer than this many times the test time is timed alone (ADR-0020)


def _out_of_time(label, notes):
    """True, with a note, once the measure passed its time limit: the tests left are left out and what was measured is still
    answered (the plugin kills the script at its timeout, and everything measured was lost; ADR-0020)"""
    if DEADLINE is None or time.perf_counter() < DEADLINE: return False
    notes.append(f'{label}: left out (the measure reached its {BUDGET_S:g} s limit)'); return True


def _slow(first_s, seconds):
    """one run already took more than SLOW_RUN_FACTOR times the whole test: that run is the measure, since the time windows repeat
    it many times (on a discrete card through OpenVINO one run of matmul 4096 took 40 s, and the windows of that one test 643 s).
    A run just above the test time still goes through the windows: alone, a run of a model compiled for throughput uses part of the
    CPU (0.07 TOPS against 0.12); ADR-0020"""
    return first_s > SLOW_RUN_FACTOR * seconds


def _slow_note(label, first_s, seconds):
    return f'{label}: one run took {first_s:.1f} s, more than {SLOW_RUN_FACTOR}x the {seconds:g} s of the test: timed by that run'


def _set_limit(budget_s):
    """the time limit counts from the start of the process, as the plugin timeout does"""
    global DEADLINE, BUDGET_S
    BUDGET_S = budget_s; DEADLINE = T0 + budget_s if budget_s is not None else None




def _median(values):
    s = sorted(values); return s[len(s) // 2]


def _time_windows(run_round, seconds):
    """runs per second: the median of TIME_WINDOWS windows that add up to 'seconds'; 'run_round' runs a batch and says how many runs it made"""
    rates = []
    for _ in range(TIME_WINDOWS):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds / TIME_WINDOWS or n == 0: n += run_round()
        rates.append(n / max(time.perf_counter() - t0, 1e-9))
    return _median(rates)


def _throughput(cm, inputs, seconds):
    q = ov.AsyncInferQueue(cm, 0)
    for _ in range(len(q)): q.start_async(inputs)                          # a warm-up round outside the clock
    q.wait_all()
    def run_round():
        for _ in range(len(q)): q.start_async(inputs)
        q.wait_all(); return len(q)
    return _time_windows(run_round, seconds)


LATENCY_REPETITIONS = 10


def _latency_ms(core, model, dev, extra, inputs):
    """a single request: the model compiled in latency mode (the throughput one spreads the work differently), each inference
    awaited to the end; the median of LATENCY_REPETITIONS (the first one, a warm-up, is left out)"""
    cm = core.compile_model(model, dev, {'PERFORMANCE_HINT': 'LATENCY', **extra}); r = cm.create_infer_request(); r.infer(inputs)
    times = []
    for _ in range(LATENCY_REPETITIONS):
        t = time.perf_counter(); r.infer(inputs); times.append((time.perf_counter() - t) * 1000)
    del r, cm
    return round(sorted(times)[len(times) // 2], 3)


def _conv_numpy(a, w):
    """the 3×3 convolution (stride 1, padding 1) in NumPy: im2col + matmul"""
    c, h = a.shape[1], a.shape[2]; p = np.pad(a[0], ((0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, i:i + h, j:j + h] for i in range(3) for j in range(3)], axis=1).reshape(c * 9, h * h)
    return (w.reshape(w.shape[0], -1) @ cols).reshape(1, w.shape[0], h, h)


def _attention_numpy(Q, W):
    """softmax(Q·Kᵀ/√d)·V in NumPy (K and V stacked in W)"""
    K, V = W[0], W[1]; s = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(Q.shape[-1])
    s = np.exp(s - s.max(-1, keepdims=True)); return (s / s.sum(-1, keepdims=True)) @ V


def _format(rng, shape):
    """(the inputs, the model operation, the operations per inference, the NumPy reference, the reduced axes)"""
    if shape[0] == 'mm':
        _, m, k, n = shape
        A = rng.standard_normal((m, k), dtype=np.float32); W = rng.standard_normal((k, n), dtype=np.float32) * 0.05
        return A, W, 2 * m * k * n, (lambda a, w: op.matmul(a, w, False, False)), (lambda A, W: A @ W), [1]
    if shape[0] == 'attn':                                                  # Q = A; K and V stacked in W
        _, heads, seq, dim = shape
        A = rng.standard_normal((1, heads, seq, dim), dtype=np.float32) * 0.5
        W = rng.standard_normal((2, 1, heads, seq, dim), dtype=np.float32) * 0.5
        def compute(a, w):
            kv = op.split(w, op.constant(np.int64(0)), 2); zero = op.constant(np.array([0], dtype=np.int64))
            return op.scaled_dot_product_attention(a, op.squeeze(kv.output(0), zero), op.squeeze(kv.output(1), zero), causal=False)
        return A, W, 4 * heads * seq * seq * dim, compute, _attention_numpy, [2, 3]
    _, c, h = shape
    A = rng.standard_normal((1, c, h, h), dtype=np.float32); W = rng.standard_normal((c, c, 3, 3), dtype=np.float32) * 0.02
    return A, W, 2 * c * c * 9 * h * h, (lambda a, w: op.convolution(a, w, [1, 1], [1, 1], [1, 1], [1, 1])), _conv_numpy, [2, 3]


def _sum(opset, y, axes):
    """the checking sum, one axis at a time (from the last to the first): on the NPU, summing 65,536 elements in a single step gave
    infinity, even though the computation checked out; the result is the same sum"""
    for axis_value in sorted(axes, reverse=True): y = opset.reduce_sum(y, opset.constant(np.array([axis_value], dtype=np.int64)), False)
    return y


def _model(A, W, compute, axes, int8):
    x = op.parameter([1], ov.Type.f32, name='x'); a = op.add(op.constant(A), x); w = op.constant(W)
    if int8:
        sa, sw = ACTIVATION_LIMIT / 127, float(np.abs(W).max()) / 127
        a = _fq(a, -128 * sa, 127 * sa); w = _fq(w, -127 * sw, 127 * sw, 255)
    y, e = compute(a, w), op.constant(np.array(axes, dtype=np.int64))
    return ov.Model([op.reduce_max(y, e, False), _sum(op, y, axes)], [x], 'ai')


def _compute(core, dev, rng, seconds, out):
    """the best checked format of each precision; the first fp16 that checks sets the startup, the compile and the precision"""
    X = np.array([0.0], dtype=np.float32); best = {'fp16': None, 'int8': None}; notes = []; out['tests'] = []
    for format_name, shape in FORMATS:
        if _out_of_time(format_name, notes): continue
        A, W, ops, compute, ref_np, axes = _format(rng, shape)
        for prec in (('fp16',) if shape[0] in FP16_ONLY else ('fp16', 'int8')):
            if _out_of_time(f'{prec} {format_name}', notes): continue
            int8 = prec == 'int8'
            ref = ref_np(np.clip(A, -128 * ACTIVATION_LIMIT / 127, ACTIVATION_LIMIT) if int8 else A, W)
            ref_max, ref_sum = ref.max(axis=tuple(axes)), ref.sum(axis=tuple(axes))
            test = {'test': format_name, 'precision': prec, 'runs_as': None, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None, 'error_pct': None,
                     'checked': False}
            out['tests'].append(test); emulated = []                     # the precisions each int8 try ran in: one note per test
            for extra in (({}, F32_OUTPUT) if int8 else ({'INFERENCE_PRECISION_HINT': 'f16'},)):
                t = time.perf_counter()
                try: cm = core.compile_model(_model(A, W, compute, axes, int8), dev, {'PERFORMANCE_HINT': 'THROUGHPUT', **extra})
                except Exception as e:                                      # noqa: BLE001
                    notes.append(f'{prec} {format_name}: could not compile ({_reason(e)})'); continue
                tc = time.perf_counter() - t
                t = time.perf_counter(); r = cm.create_infer_request().infer({0: X}); first_s = time.perf_counter() - t
                error = max(_error(r[0], ref_max), _error(r[1], ref_sum))
                test['error_pct'] = round(error * 100, 3) if np.isfinite(error) else None
                test['runs_as'] = _execution(cm)
                if int8 and test['runs_as'] not in (None, 'int8'):            # emulated: it is not int8, it does not count
                    emulated.append(test['runs_as']); del cm; continue
                if error > TOLERANCE[prec]:
                    notes.append(f'{prec} {format_name}: relative error {error:.4f} (limit {TOLERANCE[prec]}), output {_precision(cm)}')
                    del cm; continue
                if prec == 'fp16' and 'compile_s' not in out:
                    out['compile_s'] = round(tc, 2); out['startup_s'] = round(time.perf_counter() - T0, 2)
                    out['precision'] = test['runs_as'] or _precision(cm)       # the execution one; without it, the requested one
                if _slow(first_s, seconds):                                    # that run is the measure (ADR-0020)
                    tops = _tops(ops / first_s); latency = round(first_s * 1000, 3); del cm
                    notes.append(_slow_note(f'{prec} {format_name}', first_s, seconds))
                else:
                    tops = _tops(ops * _throughput(cm, {0: X}, seconds)); del cm
                    try: latency = _latency_ms(core, _model(A, W, compute, axes, int8), dev, extra, {0: X})
                    except Exception: latency = None                            # noqa: BLE001 — without latency mode: the throughput counts all the same
                note_suffix = '' if test['runs_as'] else ' (execution precision not reported by the runtime)'
                notes.append(f'{prec} {format_name}: {tops} TOPS, relative error {error:.4f}{note_suffix}')
                test.update(throughput_tops=tops, latency_ms=latency, checked=True)
                if best[prec] is None or tops > best[prec][0]: best[prec] = (tops, format_name, test['runs_as'])
                break
            if emulated and not test['checked']: notes.append(f'int8 {format_name}: emulated in {", then ".join(emulated)} (not counted)')
    for prec in ('fp16', 'int8'):
        out['checked'][prec] = best[prec] is not None
        if best[prec]: out[f'{prec}_tops'] = best[prec][0]
    out['int8_runs_as'] = best['int8'][2] if best['int8'] else None
    out['check'].append('best: ' + ', '.join(f'{p} {m[1]}' for p, m in best.items() if m) + ' (checked against NumPy by row/channel '
                        'maxima and sums); ' + '; '.join(notes))


def _matrix_x_vector(core, dev, W):
    """(the compiled matrix x vector, the shape its input takes). OpenVINO 2026.5 has no fp16 matrix x vector on ARM64 CPUs with the
    matrix first: a runtime that does not compile it gets the same product with the vector first, in fp32 (there, its fp16 reads the
    same GB/s, but its error grows with the size: 1.9% at 512 MB, against a tolerance of 2%)"""
    k = len(W)
    def compiled(shape, precision, product):
        v = op.parameter(shape, ov.Type.f32, name='v')
        return core.compile_model(ov.Model([product(v)], [v], 'gemv'), dev,
                                  {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': precision}), shape
    try: return compiled([k, 1], 'f16', lambda v: op.matmul(op.constant(W), v, False, False))
    except Exception: pass                                                  # noqa: BLE001
    return compiled([1, k], 'f32', lambda v: op.matmul(v, op.constant(W), False, True))


def _bandwidth(core, dev, rng, seconds, sizes, out):
    """the bandwidth at each size (MB, the library picks above the cache), matrix × vector checked against NumPy; the best that checked counts"""
    best, notes = None, []
    for mb in sizes:
        k = int((mb * 2 ** 20 / 2) ** 0.5)                                  # K² fp16 values ≈ mb
        label = f'matrix x vector {mb} MB'
        if _out_of_time(label, notes): continue
        test = {'test': label, 'precision': 'fp16', 'runs_as': None, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
                 'error_pct': None, 'checked': False}
        out['tests'].append(test)
        r = cm = None
        try:
            Wb = rng.standard_normal((k, k), dtype=np.float32); Wb *= 0.01   # scaled in place: one copy of the matrix in RAM
            cm, shape = _matrix_x_vector(core, dev, Wb)
            test['runs_as'] = _execution(cm) or _precision(cm)
            n_bytes = k * k * (2 if test['runs_as'] in ('fp16', 'bf16') else 4)
            vv = rng.standard_normal(shape, dtype=np.float32); r = cm.create_infer_request()
            t = time.perf_counter(); y = r.infer({0: vv})[0]; first_s = time.perf_counter() - t
            error = _error(y, Wb @ vv.ravel()); test['error_pct'] = round(error * 100, 3) if np.isfinite(error) else None
            if error > TOLERANCE['bandwidth']: notes.append(f'{label}: relative error {error:.4f}'); continue
            if _slow(first_s, seconds): rate = 1 / first_s; notes.append(_slow_note(label, first_s, seconds))
            else: rate = _time_windows(lambda: (r.infer({0: vv}), 1)[1], seconds)   # only what checked is timed
            gb_s = round(n_bytes * rate / 1e9, 1)
            test.update(bandwidth_gb_s=gb_s, checked=True); notes.append(f'{label}: {gb_s} GB/s, relative error {error:.4f}')
            if best is None or gb_s > best[0]: best = (gb_s, label)
        except Exception as e:                                              # noqa: BLE001
            notes.append(f'{label}: failed ({_reason(e)})')
        finally:                                                            # also frees the size that failed midway
            t = time.perf_counter(); r = cm = None; gc.collect()
            out['release_s'] = round(time.perf_counter() - t, 3)
    out['checked']['bandwidth'] = best is not None
    if best: out['memory_bandwidth_gb_s'] = best[0]
    out['check'].append('bandwidth best: ' + (best[1] if best else 'none') + ' (sizes above twice the cache); ' + '; '.join(notes))


def _int4_data(rng, n, k, vv):
    """the int4 weights (n x k integers in -8..7, two per byte, low nibble first), the per-row scales and the NumPy reference
    vv @ (W × scale).T, built INT4_BLOCKS rows at a time (only the packed matrix is whole in RAM)"""
    packed = np.empty((n, k // 2), dtype=np.uint8); ref = np.empty((1, n), dtype=np.float32)
    scale = (rng.random((n, 1), dtype=np.float32) * 0.01 + 0.001)
    step = max(1, -(-n // INT4_BLOCKS))
    for i in range(0, n, step):
        Wq = rng.integers(-8, 8, size=(min(step, n - i), k), dtype=np.int8)
        packed[i:i + len(Wq)] = (Wq[:, 0::2] & 0x0F) | ((Wq[:, 1::2] & 0x0F) << 4)
        ref[0, i:i + len(Wq)] = (Wq.astype(np.float32) @ vv[0]) * scale[i:i + len(Wq), 0]
    return packed, scale, ref


def _int4_compiled(core, dev, model, mb, label, notes):
    """(the compiled int4 model, what _int4_weights says of it), or (None, None) when the runtime unpacks the weights. It is asked for in
    fp16 and, only if that unpacks them, in fp32: on a CPU with AVX-512 FP16, OpenVINO 2026.5 unpacks the weights to compute in fp16 and
    keeps them packed in fp32 (ADR-0036). The RAM is always compared with what the process held before the first try: RAM that did not
    come back would hide what the second one takes"""
    ram_before = _rss_mb()
    for precision, config in (('fp16', {'INFERENCE_PRECISION_HINT': 'f16'}), ('fp32', F32_OUTPUT)):
        cm = core.compile_model(model, dev, {'PERFORMANCE_HINT': 'LATENCY', **config}); ram_after = _rss_mb(); weights = _int4_weights(cm)
        if weights is False: notes.append(f'{label}: weights unpacked by the runtime in {precision} (not counted)')
        elif weights and None not in (ram_before, ram_after) and ram_after - ram_before > INT4_RAM_FACTOR * mb:
            notes.append(f'{label}: the model compiled in {precision} took {ram_after - ram_before} MB of RAM for {mb} MB of int4 weights '
                         '(weights unpacked by the runtime, not counted)')
        else: return cm, weights
        cm = None; gc.collect()                                             # its RAM comes back before the next try
    return None, None


def _int4(core, dev, rng, seconds, out, mb):
    """the generation of an LLM with int4 weights (matrix × vector; the weight compression pattern OpenVINO recognizes: i4
    constant → convert → × per-channel scale); measures the GB/s of the compressed weights and the TOPS; checked against NumPy. Outside the score"""
    k = INT4_K; n = max(1, int(mb * 2 ** 20 * 2 / k))                    # int4 weights = mb (the smallest size above twice the cache)
    label = f'int4 LLM decode {k}x{n} ({mb} MB of weights)'
    if _out_of_time(label, out['check']): return
    t = {'test': label, 'precision': 'int4', 'runs_as': None, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
         'error_pct': None, 'checked': False}; out['tests'].append(t)
    cm = r = None
    try:
        vv = rng.standard_normal((1, k), dtype=np.float32)
        packed, scale, ref = _int4_data(rng, n, k, vv)
        w = op.multiply(op.convert(op.constant(ov.Tensor(packed, [n, k], ov.Type.i4)), ov.Type.f16), op.constant(scale.astype(np.float16)))
        v = op.parameter([1, k], ov.Type.f32, name='v')
        model = ov.Model([op.matmul(v, op.convert(w, ov.Type.f32), False, True)], [v])
        cm, weights = _int4_compiled(core, dev, model, mb, label, out['check'])
        if cm is None: return
        t['runs_as'] = 'int4' if weights else None                            # the weights precision; None: the runtime does not show it
        if weights is None: out['check'].append(f'{label}: this runtime does not show the weights format')
        r = cm.create_infer_request(); t0 = time.perf_counter(); y = r.infer({0: vv})[0]; first_s = time.perf_counter() - t0
        error = _error(y, ref); t['error_pct'] = round(error * 100, 3) if np.isfinite(error) else None
        if error > TOLERANCE['fp16']: out['check'].append(f'{label}: relative error {error:.4f}'); return
        if _slow(first_s, seconds): rate = 1 / first_s; out['check'].append(_slow_note(label, first_s, seconds))
        else: rate = _time_windows(lambda: (r.infer({0: vv}), 1)[1], seconds)
        t.update(bandwidth_gb_s=round(n * k / 2 * rate / 1e9, 1), throughput_tops=round(2 * n * k * rate / 1e12, 3), checked=True)
        out['check'].append(f'{label}: {t["bandwidth_gb_s"]} GB/s of int4 weights, relative error {error:.4f}')
    except Exception as e:                                                  # noqa: BLE001 — runtime or chip without int4
        out['check'].append(f'{label}: not available ({_reason(e)})')
    finally: cm = r = None; gc.collect()                                    # also frees on failure midway


def main(dev, seconds, sizes=(128,), budget_s=None):
    _set_limit(budget_s); core = ov.Core(); rng = np.random.default_rng(0); out = {'checked': {}, 'check': []}
    _compute(core, dev, rng, seconds, out)
    _int4(core, dev, rng, seconds, out, min(sizes))
    _bandwidth(core, dev, rng, seconds, sizes, out)
    out.update(transfer_gb_s=None, memory_released=None)                    # OpenVINO does not report the chip memory
    out['check'] = '; '.join(out['check'])
    return out


if __name__ == '__main__':
    sizes = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [128]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else None             # the time limit the plugin gives (ADR-0020)
    try: print(json.dumps(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2.0, sizes, budget)))
    except Exception as e: print(json.dumps({'problem': f'the OpenVINO measurement failed: {_reason(e, 200)}'}))  # noqa: BLE001
