"""Runs in the Python that has wgpu: the memory bandwidth of one GPU through Vulkan (ADR-0024).
  python -I _measure_vulkan.py <device> <seconds> <sizes MB,…> [<time limit s> [<PCI model or -> [<order in that model>
    [<how many of that model>]]]]
  →  the last line is a JSON
The device is the Vulkan index of the inventory (vulkaninfo); the process finds it among its own Vulkan devices by the PCI model and
its order in that model (wgpu lists every API and skips some devices; those of Vulkan come in the order of the driver, as in
vulkaninfo). When it does not see as many of that model as vulkaninfo, the order says nothing, and it measures none.
Bandwidth: matrix × vector in a compute shader (one workgroup per row, vec4 loads of fp32), so each dispatch reads the whole
matrix, like an LLM generating text; checked against NumPy, the whole vector. Each run submits as many dispatches as fill
RUN_TARGET_S and reads the result back once, so the read back is a small share of the time. Only the bandwidth: a portable shader does not reach the matrix units
of a GPU, so this runtime gives no TOPS (ADR-0024)."""
import time
T0 = time.perf_counter()
import json, math, sys

try:
    import numpy as np
    import wgpu
    MISSING = None
except ImportError as e:                       # the measurement needs both
    MISSING = e.name or str(e)

TOLERANCE = {'bandwidth': 0.01}
TIME_WINDOWS = 3               # the time of each test in 3 windows; the median counts (ADR-0006)
RUN_TARGET_S = 0.2             # each run (one submission, one read back) lasts about this long; on an RTX 4060 Laptop, 512 MB:
                               # 10 ms runs gave 219 GB/s, 50 ms 234.5, 200 ms 241.8 (CUDA: 248.2) — ADR-0024
MAX_DISPATCHES_PER_RUN = 10000
WORKGROUP = 256
MAX_GROUPS_PER_DIMENSION = 65535   # the WebGPU limit of workgroups per dispatch dimension
DEADLINE = None                # past this time (perf_counter) no test starts; main sets it from the limit the plugin gives
BUDGET_S = None
SLOW_RUN_FACTOR = 5            # a run longer than this many times the test time is timed alone (ADR-0020)

SHADER = """
@group(0) @binding(0) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
const ROWS: u32 = {rows}u;
const K4: u32 = {k4}u;
var<workgroup> part: array<f32, {wg}>;
@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = g.x + g.y * {per_dim}u;
    var s = 0.0;
    if (row < ROWS) {{ for (var i = t; i < K4; i += {wg}u) {{ s += dot(W[row * K4 + i], v[i]); }} }}
    part[t] = s;
    workgroupBarrier();
    for (var w = {half}u; w > 0u; w >>= 1u) {{ if (t < w) {{ part[t] += part[t + w]; }} workgroupBarrier(); }}
    if (t == 0u && row < ROWS) {{ y[row] = part[0]; }}
}}"""


def _set_limit(budget_s):
    """the time limit counts from the start of the process, as the plugin timeout does"""
    global DEADLINE, BUDGET_S
    BUDGET_S = budget_s; DEADLINE = T0 + budget_s if budget_s is not None else None


def _out_of_time(label, notes):
    """True, with a note, once the measure passed its time limit: the tests left are left out and what was measured is still
    answered (the plugin kills the script at its timeout; ADR-0020)"""
    if DEADLINE is None or time.perf_counter() < DEADLINE: return False
    notes.append(f'{label}: left out (the measure reached its {BUDGET_S:g} s limit)'); return True


def _slow(first_s, seconds):
    """the checking run already took more than SLOW_RUN_FACTOR times the whole test: that run is the measure (ADR-0020)"""
    return first_s > SLOW_RUN_FACTOR * seconds


def _slow_note(label, first_s, seconds):
    return f'{label}: one run took {first_s:.1f} s, more than {SLOW_RUN_FACTOR}x the {seconds:g} s of the test: timed by that run'


def _median(values):
    s = sorted(values); return s[len(s) // 2]


def _throughput(run, seconds, windows=TIME_WINDOWS):
    """dispatches per second: the median of `windows` windows that add up to `seconds`; each run returns how many dispatches it
    finished (it returns once their result is back in the host), and each window has at least one run"""
    rates = []
    for _ in range(windows):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds / windows or n == 0: n += run()
        rates.append(n / max(time.perf_counter() - t0, 1e-9))
    return _median(rates)


def _dispatches_per_run(first_s):
    """how many dispatches fill RUN_TARGET_S, from the time of one: at least 1 (a slow GPU runs one per run, so the slow-run rule
    of ADR-0020 compares the same unit that is timed)"""
    if first_s <= 0: return MAX_DISPATCHES_PER_RUN
    return max(1, min(MAX_DISPATCHES_PER_RUN, round(RUN_TARGET_S / first_s)))


def _first_line(e): return (str(e).splitlines() or [type(e).__name__])[0][:200]


def _error(y, ref):
    """relative error of the whole vector against the NumPy reference; inf when the result has a NaN or an infinity"""
    y = np.asarray(y, dtype=np.float64).ravel(); ref = np.asarray(ref, dtype=np.float64).ravel()
    if y.shape != ref.shape or not np.all(np.isfinite(y)): return float('inf')
    return float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-12))


def pick(adapters, index, model, ordinal, count=None):
    """the Vulkan adapter (not software) with this PCI model ('pci:vvvv:dddd') that is the `ordinal`-th of the `count` of that model;
    None without a model, when it is not there or when this process sees another number of them (no guess). `index` is only named in the problem"""
    vulkan = [a for a in adapters if a.info.get('backend_type') == 'Vulkan' and a.info.get('adapter_type') != 'CPU']
    if not model or model == '-': return None                         # vulkaninfo's index also counts software devices: no guess
    vendor, device = (int(x, 16) for x in model.split(':')[1:3])
    same = [a for a in vulkan if a.info.get('vendor_id') == vendor and a.info.get('device_id') == device]
    if count and len(same) != count: return None                      # one of two identical cards is missing: which one?
    return same[ordinal] if ordinal < len(same) else None


def _device(index, model, ordinal, count=None):
    """(the wgpu device, its name), or None when this process does not see that Vulkan device"""
    adapter = pick(wgpu.gpu.enumerate_adapters_sync(), index, model, ordinal, count)
    if adapter is None: return None
    limits = adapter.limits
    device = adapter.request_device_sync(required_limits={k: limits[k] for k in ('max-storage-buffer-binding-size', 'max-buffer-size')})
    return device, adapter.info.get('device')


def _case(device, mb, rng):
    """the matrix × vector of `mb` MB on the device: (run, first result, NumPy reference, bytes read per dispatch, seconds of the
    first run, seconds to build the pipeline). run() submits _dispatches_per_run dispatches, waits for them and returns how many"""
    k = int((mb * 2 ** 20 / 4) ** 0.5) // 4 * 4
    limit = device.limits['max-storage-buffer-binding-size']
    if k * k * 4 > limit:                                                   # refused before the matrix takes the host RAM
        raise MemoryError(f'{k * k * 4 // 2 ** 20} MB is above the {limit // 2 ** 20} MB a shader can read in one buffer on this device')
    W = rng.standard_normal((k, k), dtype=np.float32); W *= 0.01            # scaled in place: one copy of the matrix in RAM (ADR-0014)
    v = rng.standard_normal(k, dtype=np.float32)
    code = SHADER.format(rows=k, k4=k // 4, wg=WORKGROUP, half=WORKGROUP // 2, per_dim=MAX_GROUPS_PER_DIMENSION)
    t = time.perf_counter()
    pipeline = device.create_compute_pipeline(layout='auto', compute={'module': device.create_shader_module(code=code), 'entry_point': 'main'})
    compile_s = round(time.perf_counter() - t, 2)
    buffers = [device.create_buffer_with_data(data=a, usage=wgpu.BufferUsage.STORAGE) for a in (W, v)]
    out = device.create_buffer(size=k * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    group = device.create_bind_group(layout=pipeline.get_bind_group_layout(0),
                                     entries=[{'binding': i, 'resource': {'buffer': b}} for i, b in enumerate(buffers + [out])])
    groups = (min(k, MAX_GROUPS_PER_DIMENSION), -(-k // MAX_GROUPS_PER_DIMENSION), 1)
    def submit(n):
        encoder = device.create_command_encoder()
        for _ in range(n):
            p = encoder.begin_compute_pass(); p.set_pipeline(pipeline); p.set_bind_group(0, group); p.dispatch_workgroups(*groups); p.end()
        device.queue.submit([encoder.finish()])
        return device.queue.read_buffer(out)                                 # returns when the dispatches are done
    t = time.perf_counter(); first = np.frombuffer(submit(1), dtype=np.float32).copy(); first_s = time.perf_counter() - t
    ref = W @ v
    n = _dispatches_per_run(first_s)
    return (lambda: (submit(n), n)[1]), first, ref, W.nbytes, first_s, compile_s


def _bandwidth(device, seconds, sizes, out):
    """the bandwidth at each size (MB, the library picks above the GPU cache), checked against NumPy; the best that checked counts"""
    rng = np.random.default_rng(1) if MISSING is None and hasattr(np, 'random') else None
    best, notes = None, []; out.setdefault('tests', [])
    for mb in sizes:
        label = f'matrix x vector {mb} MB'
        if _out_of_time(label, notes): continue
        t = {'test': label, 'precision': 'fp16', 'runs_as': 'fp32', 'throughput_tops': None, 'bandwidth_gb_s': None, 'latency_ms': None,
             'error_pct': None, 'checked': False}; out['tests'].append(t)
        run = first = ref = None
        try:
            run, first, ref, nbytes, first_s, compile_s = _case(device, mb, rng)
            out.setdefault('compile_s', compile_s)
            error = _error(first, ref); first = ref = None
            t['error_pct'] = round(error * 100, 3) if math.isfinite(error) else None
            if not error <= TOLERANCE['bandwidth']: notes.append(f'{label}: relative error {error:.4f}'); continue
            out.setdefault('startup_s', round(time.perf_counter() - T0, 2))      # the first CHECKED result
            if _slow(first_s, seconds): rate = 1 / first_s; notes.append(_slow_note(label, first_s, seconds))
            else: rate = _throughput(run, seconds)                           # only what checked is timed
            gb_s = round(nbytes * rate / 1e9, 1)
            t.update(bandwidth_gb_s=gb_s, checked=True); notes.append(f'{label}: {gb_s} GB/s, relative error {error:.4f}')
            if best is None or gb_s > best[0]: best = (gb_s, label)
        except Exception as e:                                              # noqa: BLE001 — out of memory for this size, a lost device
            notes.append(f'{label}: failed ({_first_line(e)[:100]})')
        finally:
            run = first = ref = None
    out['checked']['bandwidth'] = best is not None
    if best: out['memory_bandwidth_gb_s'] = best[0]
    out['check'].append(f'bandwidth best: {best[1] if best else "none"} (matrix x vector in a Vulkan compute shader, checked against '
                        'NumPy); ' + '; '.join(notes))


def main(index, seconds, sizes=(256,), budget_s=None, model='-', ordinal=0, count=None):
    if MISSING: return {'problem': f'the Python of Vulkan lacks the module {MISSING}', 'hint': 'pip install wgpu numpy in that Python'}
    _set_limit(budget_s)
    found = _device(index, model, ordinal, count)
    if found is None:
        return {'problem': f'this Python does not see the Vulkan device {index} ({model}, number {ordinal} of that model)',
                'hint': 'update the GPU driver and wgpu; hw-ai-probe get devices shows vulkan:<n> for each GPU'}
    device, name = found
    out = {'checked': {}, 'check': [f'device: {name}']}
    _bandwidth(device, seconds, sizes, out)
    # no compute; wgpu frees the buffers later (no release time) and does not report the device memory
    out.update(precision=None, int8_runs_as=None, transfer_gb_s=None, release_s=None, memory_released=None)
    for k in ('compile_s', 'startup_s'): out.setdefault(k, None)
    out['check'] = '; '.join(out['check'])
    return out


def answer(argv):
    """the answer for the command line (device, seconds, sizes, time limit, PCI model, order, how many): the measurement, or what to do"""
    try:
        sizes = [int(x) for x in argv[3].split(',')] if len(argv) > 3 else [256]
        budget = float(argv[4]) if len(argv) > 4 else None                 # the time limit the plugin gives (ADR-0020)
        model = argv[5] if len(argv) > 5 else '-'
        ordinal = int(argv[6]) if len(argv) > 6 else 0
        count = int(argv[7]) if len(argv) > 7 else None
        return main(int(argv[1]), float(argv[2]) if len(argv) > 2 else 2.0, sizes, budget, model, ordinal, count)
    except Exception as e:                                                  # noqa: BLE001
        return {'problem': f'the Vulkan measurement failed: {_first_line(e)}',
                'hint': 'check the device (vulkan:<n> in hw-ai-probe get devices) and update the GPU driver and wgpu'}


if __name__ == '__main__':
    print(json.dumps(answer(sys.argv)))
