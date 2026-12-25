"""Runs in the Python that has ONNX Runtime with DirectML: the measured AI capability of one DXGI adapter.
  python -I _measure_directml.py <adapter> <seconds> <sizes MB,…> [<time limit s> [<adapter LUID or ->]]  →  the last line is a JSON
The adapter is the DXGI index of the inventory; with its LUID, the script measures the adapter with that LUID in its own DXGI order
(the order ONNX Runtime numbers by, which can differ between processes on a hybrid laptop).
Compute: a few FORMATS (square matmul, LLM prefill matmul, 3×3 convolution) in fp16 and, for the matmuls, in int8 (MatMulInteger,
int32 accumulation). The operands are initializers of the model: ONNX Runtime loads them on the adapter once, and each run brings
back only the maximum and the sum of each row/channel (bringing back the whole result would measure the copy). Each format is
checked against NumPy by those maxima and sums; the best format that checked counts.
Every session runs on the adapter alone: ONNX Runtime silently moves the nodes an adapter cannot run to the CPU (fp16 on a GPU
without 16-bit shader math, such as a Haswell or Kepler GPU), so the CPU fallback is refused; an adapter without fp16 runs the fp16
tests in fp32 and says so (precision f32).
Bandwidth: matrix × vector (reads the whole matrix on each run, like an LLM generating text), checked against NumPy.
Also: the time to the first checked result (startup_s) and the time to load the first model on the adapter (compile_s).
One adapter per process: in one process, ONNX Runtime 1.24 fails on adapter 1 after a session on adapter 0 (ADR-0015)."""
import time
T0 = time.perf_counter()
import importlib.util, json, math, os, sys

try:
    import numpy as np
    import onnxruntime as ort
    from onnx import helper, numpy_helper, TensorProto
    MISSING = None
except ImportError as e:                       # the measurement needs the three; detection needs only onnxruntime
    MISSING = e.name or str(e)

PROVIDER = 'DmlExecutionProvider'
OPSET, IR_VERSION = 17, 8      # the onnx package writes a newer IR than some ONNX Runtime builds read (onnx 1.23: IR 14; ORT 1.24: up to 13)
FORMATS = (('matmul 4096', ('mm', 4096, 4096, 4096)), ('matmul 512x4096 (LLM prefill)', ('mm', 512, 4096, 4096)),
           ('conv3x3 512ch 28x28', ('conv', 512, 28)))
# relative error allowed, by the precision that ran. int8: the integer result goes through fp32 for the sums (rounding ~1e-6); the
# wrong int8 of two 2013 GPUs gave 1.0 and ~7000
TOLERANCE = {'fp16': 0.01, 'fp32': 0.001, 'int8': 1e-4, 'bandwidth': 0.01}
TOPS_DECIMALS = 2              # the same in every measuring script; below 0.1 TOPS, _tops keeps two significant digits
TIME_WINDOWS = 3               # the time of each test in 3 windows; the median counts (ADR-0006)
LATENCY_REPETITIONS = 3        # a single run of matmul 4096 takes ~6 s on a 2013 integrated GPU
CHECK_BLOCK_ROWS = 1024        # the bandwidth reference in blocks of rows: the whole matrix in fp32 never sits in RAM twice
SIZE_BYTES = {'fp16': 2, 'fp32': 4}
DEADLINE = None                # past this time (perf_counter) no test starts; main sets it from the limit the plugin gives
BUDGET_S = None
SLOW_RUN_FACTOR = 5            # a run longer than this many times the test time is timed alone (ADR-0020)


def _tops(ops_per_s):
    """TOPS with TOPS_DECIMALS decimals; below that, two significant digits (0.023 TOPS, a 2013 integrated GPU, is not 0.02)"""
    tops = ops_per_s / 1e12
    return round(tops, max(TOPS_DECIMALS, 1 - math.floor(math.log10(tops)))) if tops > 0 else 0.0


def _set_limit(budget_s):
    """the time limit counts from the start of the process, as the plugin timeout does"""
    global DEADLINE, BUDGET_S
    BUDGET_S = budget_s; DEADLINE = T0 + budget_s if budget_s is not None else None


def _out_of_time(label, notes):
    """True, with a note, once the measure passed its time limit: the tests left are left out and what was measured is still
    answered (the plugin kills the script at its timeout, and everything measured would be lost; ADR-0020)"""
    if DEADLINE is None or time.perf_counter() < DEADLINE: return False
    notes.append(f'{label}: left out (the measure reached its {BUDGET_S:g} s limit)'); return True


def _slow(first_s, seconds):
    """the checking run already took more than SLOW_RUN_FACTOR times the whole test: that run is the measure (the time windows would
    repeat it; one matmul 4096 takes ~6 s on a 2013 integrated GPU); ADR-0020"""
    return first_s > SLOW_RUN_FACTOR * seconds


def _slow_note(label, first_s, seconds):
    return f'{label}: one run took {first_s:.1f} s, more than {SLOW_RUN_FACTOR}x the {seconds:g} s of the test: timed by that run'


def _median(values):
    s = sorted(values); return s[len(s) // 2]


def _throughput(run, seconds, windows=TIME_WINDOWS):
    """runs per second: the median of `windows` windows that add up to `seconds`; each run returns when the adapter is done (its
    outputs are back in the host), and each window has at least one run"""
    rates = []
    for _ in range(windows):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds / windows or n == 0: run(); n += 1
        rates.append(n / max(time.perf_counter() - t0, 1e-9))
    return _median(rates)


def _latency_ms(run):
    """a single request: the median of LATENCY_REPETITIONS runs"""
    times = []
    for _ in range(LATENCY_REPETITIONS):
        t = time.perf_counter(); run(); times.append((time.perf_counter() - t) * 1000)
    return round(_median(times), 3)


def _session(model, dev):
    """a session on adapter `dev` alone: the CPU fallback refused (a node the adapter cannot run fails the session instead of running
    on the processor); no graph optimization (the operands are initializers: constant folding would compute the test ahead of time).
    The runtime's own telemetry events are turned off first: the Windows event log builds ignore its variable
    (QUIET_ENV in directml.py) and have only this function (ADR-0023)"""
    getattr(ort, 'disable_telemetry_events', lambda: None)()
    so = ort.SessionOptions(); so.log_severity_level = 3
    so.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model, so, providers=[(PROVIDER, {'device_id': dev})])


def _dtype(precision): return {'fp16': np.float16, 'fp32': np.float32, 'int8': np.int8}[precision]


def _model(nodes, initializers, outputs):
    """an ONNX model with no inputs: the operands are `initializers` ({name: array}); the outputs are fp32"""
    g = helper.make_graph(nodes, 'ai', [], [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outputs],
                          initializer=[numpy_helper.from_array(v, k) for k, v in initializers.items()])
    return helper.make_model(g, opset_imports=[helper.make_opsetid('', OPSET)], ir_version=IR_VERSION).SerializeToString()


def _to_fp32(nodes, y, precision, name):
    """the nodes plus a Cast of `y` to fp32 when it is not fp32 already; returns (nodes, the fp32 name)"""
    if precision == 'fp32': return nodes, y
    return nodes + [helper.make_node('Cast', [y], [name], to=TensorProto.FLOAT)], name


def _tiny(precision):
    """a 16×16 matmul in that float type: whether the adapter runs it by itself"""
    x = np.ones((16, 16), dtype=_dtype(precision))
    nodes, y = _to_fp32([helper.make_node('MatMul', ['a', 'b'], ['y'])], 'y', precision, 'out')
    return _model(nodes, {'a': x, 'b': x}, [y])


def _float_type(dev):
    """('fp16', None) when the adapter runs an fp16 matmul by itself; else ('fp32', why fp16 failed): the fp16 tests run in fp32 and the
    reason goes to `check` (any failure counts: the runtime has no 'fp16 supported' query); neither: the error goes up"""
    try:
        _session(_tiny('fp16'), dev); return 'fp16', None
    except Exception as e: why = _first_line(e)                             # noqa: BLE001
    _session(_tiny('fp32'), dev); return 'fp32', why


def _first_line(e): return (str(e).splitlines() or [type(e).__name__])[0][:200]


def _conv_numpy(a, w):
    """the 3×3 convolution (stride 1, padding 1) in NumPy: im2col + matmul"""
    c, h = a.shape[1], a.shape[2]; p = np.pad(a[0], ((0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, i:i + h, j:j + h] for i in range(3) for j in range(3)], axis=1).reshape(c * 9, h * h)
    return (w.reshape(w.shape[0], -1) @ cols).reshape(1, w.shape[0], h, h)


def _int_reference(A, W):
    """the exact int8 matmul: in float64 the products and sums of int8 (at most 127² × k, below 2^53 for any k used here) are exact,
    and NumPy runs it on BLAS (it has none for integers: in int64, matmul 4096 took over 10 minutes on a 2013 laptop CPU)"""
    return A.astype(np.float64) @ W.astype(np.float64)


def _ops(shape):
    if shape[0] == 'mm': _, m, k, n = shape; return 2 * m * k * n
    _, c, h = shape; return 2 * c * c * 9 * h * h


def _case(rng, shape, precision):
    """(the model, the NumPy reference (maxima, sums)) of one format in one precision ('fp16', 'fp32' or 'int8')"""
    if shape[0] == 'mm':
        _, m, k, n = shape; axes = [1]
        if precision == 'int8':
            A = rng.integers(-127, 128, (m, k), dtype=np.int8); W = rng.integers(-127, 128, (k, n), dtype=np.int8)
            nodes, ref = [helper.make_node('MatMulInteger', ['A', 'W'], ['y'])], _int_reference(A, W)
        else:
            A = rng.standard_normal((m, k), dtype=np.float32).astype(_dtype(precision))
            W = (rng.standard_normal((k, n), dtype=np.float32) * 0.05).astype(_dtype(precision))
            nodes, ref = [helper.make_node('MatMul', ['A', 'W'], ['y'])], A.astype(np.float32) @ W.astype(np.float32)
    else:
        _, c, h = shape; axes = [2, 3]
        A = rng.standard_normal((1, c, h, h), dtype=np.float32).astype(_dtype(precision))
        W = (rng.standard_normal((c, c, 3, 3), dtype=np.float32) * 0.02).astype(_dtype(precision))
        nodes, ref = [helper.make_node('Conv', ['A', 'W'], ['y'], pads=[1, 1, 1, 1])], _conv_numpy(A.astype(np.float32), W.astype(np.float32))
    nodes, y = _to_fp32(nodes, 'y', precision, 'yf')                     # int8 → int32 → fp32 for the reductions
    nodes += [helper.make_node('ReduceMax', [y], ['max'], axes=axes, keepdims=0), helper.make_node('ReduceSum', [y, 'axes'], ['sum'], keepdims=0)]
    model = _model(nodes, {'A': A, 'W': W, 'axes': np.array(axes, dtype=np.int64)}, ['max', 'sum'])
    return model, (ref.max(axis=tuple(axes)), ref.sum(axis=tuple(axes)))


def _error(got, ref):
    got, ref = np.asarray(got, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    return float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-12))


def _check(kind):
    """the check of a compute test against its tolerance (TOLERANCE[kind]): the maxima and the sums of each row/channel. An error that
    is not finite fails (the GPU max skips NaN, so NaN shows only in the sums, and Python's max(small, nan) is the small one)"""
    def check(outputs, ref):
        errors = [_error(outputs[0], ref[0]), _error(outputs[1], ref[1])]
        e = max(errors) if all(math.isfinite(x) for x in errors) else math.inf
        return e <= TOLERANCE[kind], e, f'maxima and sums of each row/channel vs NumPy, relative error {e:.2e}'
    return check


def _test(name, prec, runs_as, out, best, notes, create, check, ops, seconds):
    """one format in one precision: create() gives (run, reference); a result that does not check is neither timed nor counted; a
    failure while building (out of memory, an operation the adapter cannot run alone) is a note, not a crash; past the time limit
    it does not start; a checking run slower than the test is the measure (ADR-0020)"""
    if _out_of_time(f'{prec} {name}', notes): return
    t = {'test': name, 'precision': prec, 'runs_as': runs_as, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
         'error_pct': None, 'checked': False}; out['tests'].append(t)
    run = ref = None
    try:
        run, ref = create()
        t0 = time.perf_counter(); y = run(); first_s = time.perf_counter() - t0
        ok, error, text = check(y, ref); y = None
        t['error_pct'] = round(error * 100, 3) if error is not None and math.isfinite(error) else None   # a failure is not an error of 0
        if not ok: notes.append(f'{prec} {name}: {text}'); return
        out.setdefault('startup_s', round(time.perf_counter() - T0, 2))
        if _slow(first_s, seconds):
            tops = _tops(ops / first_s); latency = round(first_s * 1000, 3); notes.append(_slow_note(f'{prec} {name}', first_s, seconds))
        else:
            tops = _tops(ops * _throughput(run, seconds)); latency = _latency_ms(run)
        t.update(throughput_tops=tops, latency_ms=latency, checked=True); notes.append(f'{prec} {name}: {tops} TOPS, {text}')
        if best[prec] is None or tops > best[prec][0]: best[prec] = (tops, name)
    except Exception as e:                                                  # noqa: BLE001
        notes.append(f'{prec} {name}: not available ({_first_line(e)[:80]})')
    finally:
        run = ref = None


def _compute(dev, fp, seconds, out):
    """each format in fp16 (run as `fp`) and, the matmuls, in int8. The int8 tests say runs_as null: the model is int8, but DirectML
    does not say whether the adapter runs it in int8 units or emulates it"""
    rng = np.random.default_rng(0); best = {'fp16': None, 'int8': None}; notes = []; out['tests'] = []
    for name, shape in FORMATS:
        for prec, kind, runs_as in [('fp16', fp, fp)] + ([('int8', 'int8', None)] if shape[0] == 'mm' else []):
            def create(shape=shape, kind=kind):
                model, ref = _case(rng, shape, kind)
                t = time.perf_counter(); s = _session(model, dev)
                out.setdefault('compile_s', round(time.perf_counter() - t, 2))
                return (lambda: s.run(None, {})), ref
            _test(name, prec, runs_as, out, best, notes, create, _check(kind), _ops(shape), seconds)
    notes.append('attention and int4: not measured in this runtime')
    for prec in ('fp16', 'int8'):
        out['checked'][prec] = best[prec] is not None
        if best[prec]: out[f'{prec}_tops'] = best[prec][0]
    out['check'].append('best: ' + ', '.join(f'{p} {m[1]}' for p, m in best.items() if m) + '; ' + '; '.join(notes))


def _bandwidth(dev, fp, seconds, sizes, out):
    """the bandwidth at each size (MB): matrix × vector in `fp`, checked against NumPy; the best that checked counts"""
    rng = np.random.default_rng(1); best, notes = None, []
    for mb in sizes:
        k = int((mb * 2 ** 20 / SIZE_BYTES[fp]) ** 0.5); label = f'matrix x vector {mb} MB'
        if _out_of_time(label, notes): continue
        t = {'test': label, 'precision': 'fp16', 'runs_as': fp, 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
             'error_pct': None, 'checked': False}; out['tests'].append(t)
        W = s = None
        try:
            W = rng.standard_normal((k, k), dtype=np.float32); W *= 0.01; W = W.astype(_dtype(fp), copy=False)   # scaled in place (ADR-0014)
            v = rng.standard_normal((k, 1), dtype=np.float32).astype(_dtype(fp), copy=False)
            nodes, y = _to_fp32([helper.make_node('MatMul', ['W', 'v'], ['y'])], 'y', fp, 'out')
            s = _session(_model(nodes, {'W': W, 'v': v}, [y]), dev); run = lambda: s.run(None, {})
            v32 = v.astype(np.float32)
            ref = np.concatenate([W[i:i + CHECK_BLOCK_ROWS].astype(np.float32) @ v32 for i in range(0, k, CHECK_BLOCK_ROWS)])
            t0 = time.perf_counter(); y = run()[0]; first_s = time.perf_counter() - t0
            error = _error(y, ref); y = None; t['error_pct'] = round(error * 100, 3) if math.isfinite(error) else None
            if not error <= TOLERANCE['bandwidth']: notes.append(f'{label}: relative error {error:.4f}'); continue
            if _slow(first_s, seconds): rate = 1 / first_s; notes.append(_slow_note(label, first_s, seconds))
            else: rate = _throughput(run, seconds)                          # only what checked is timed
            gb_s = round(W.nbytes * rate / 1e9, 1)
            t.update(bandwidth_gb_s=gb_s, checked=True); notes.append(f'{label}: {gb_s} GB/s, relative error {error:.4f}')
            if best is None or gb_s > best[0]: best = (gb_s, label)
        except Exception as e:                                              # noqa: BLE001 — out of memory for this size
            notes.append(f'{label}: failed ({_first_line(e)[:80]})')
        finally:
            W = s = None
    out['checked']['bandwidth'] = best is not None
    if best: out['memory_bandwidth_gb_s'] = best[0]
    out['check'].append(f'bandwidth best: {best[1] if best else "none"}; ' + '; '.join(notes))


def main(dev, seconds, sizes=(64,), budget_s=None):
    if MISSING: return {'problem': f'the Python of DirectML lacks the module {MISSING}',
                        'hint': 'pip install onnxruntime-directml numpy onnx in that Python'}
    _set_limit(budget_s); ort.set_default_logger_severity(3)
    out = {'checked': {}, 'check': []}
    fp, why = _float_type(dev)
    out['precision'] = 'f16' if fp == 'fp16' else 'f32'
    if why: out['check'].append(f'fp16 runs as fp32: {why}')
    _compute(dev, fp, seconds, out)
    _bandwidth(dev, fp, seconds, sizes, out)
    out.update(transfer_gb_s=None, release_s=None, memory_released=None)     # DirectML does not report the adapter memory
    out['int8_runs_as'] = None                       # nor whether int8 runs in int8 units: not asserted (still counted when it checks)
    for k in ('compile_s', 'startup_s'): out.setdefault(k, None)
    out['check'] = '; '.join(out['check'])
    return out


DXGI_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'dxgi.py')


def _adapters():
    """the DXGI adapters as THIS process sees them, from the inventory's dxgi.py loaded by file (-I leaves the package off the path)"""
    spec = importlib.util.spec_from_file_location('_hw_ai_probe_dxgi', DXGI_FILE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.list_all()


def adapter_index(dev, luid, adapters=None):
    """the ONNX Runtime device_id of the adapter with this LUID: its index in the DXGI order of this process. Without a LUID, without
    DXGI, or with a LUID this process does not list: dev, the index the plugin gave"""
    if not luid: return dev
    try: listed = _adapters() if adapters is None else adapters
    except Exception: return dev                                            # noqa: BLE001
    return next((a['index'] for a in listed if (a.get('luid') or '').lower() == luid.lower()), dev)


def answer(argv):
    """the answer for the command line (adapter, seconds, sizes, time limit, LUID): the measurement, or the problem and what to do"""
    try:
        sizes = [int(x) for x in argv[3].split(',')] if len(argv) > 3 else [64]
        budget = float(argv[4]) if len(argv) > 4 else None                 # the time limit the plugin gives (ADR-0020)
        luid = argv[5] if len(argv) > 5 and argv[5] != '-' else None
        return main(adapter_index(int(argv[1]), luid), float(argv[2]) if len(argv) > 2 else 2.0, sizes, budget)
    except Exception as e:                                                  # noqa: BLE001
        return {'problem': f'the DirectML measurement failed: {_first_line(e)}',
                'hint': 'check the adapter index (directml:<n> in hw-ai-probe get devices) and update the GPU driver and onnxruntime-directml'}


if __name__ == '__main__':
    print(json.dumps(answer(sys.argv)))
