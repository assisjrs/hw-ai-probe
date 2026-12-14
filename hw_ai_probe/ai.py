"""The AI capability of each chip: a score for the machine and for each chip, and the AI TOPS.
Hardware only: synthetic operations, no model and no task.
  declared   what the chip promises: the runtime catalogue or the driver arithmetic (the plugin says which), or the arithmetic
             from the CPU instruction sets (cores × clock × operations per cycle); the RAM bandwidth from the modules
  measured   int8 and fp16 matrix multiplication (compute) and matrix × vector (bandwidth: the bottleneck of an LLM generating text), in
             the chip's own runtime (plugin with measure_ai_on), each checked against the CPU; one that does not check does not count
  score      of the chip: geometric mean of compute, bandwidth and capacity, each divided by the REFERENCE (worth 1000) — fixed and
             uncapped, for old machines (below 1000) and future ones (above); of the machine: the best chip and the sum of the chips
No state: nothing is written here."""
import contextlib, math, numbers, threading, time

from hw_ai_probe.inventory import backends as _backends
from hw_ai_probe import power

# the score reference (the chip worth 1000 points); changing these numbers changes every score: it is a new contract version
REFERENCE = {'compute_tops': 10.0, 'memory_bandwidth_gb_s': 100.0, 'memory_mb': 8192, 'score': 1000}   # ADR-0008


def memory_axis(mb):
    """the memory axis of the score: linear up to the reference; above it, 1 point each time
    it doubles (8 GB = 1, 16 = 2, 32 = 3, 64 = 4, 128 = 5). More memory always adds (a bigger model fits), but does not dominate: a CPU
    with 128 GB does not outscore a much faster card on quantity alone"""
    r = mb / REFERENCE['memory_mb']
    return r if r <= 1 else 1 + math.log2(r)
AI_TYPES = ('cpu', 'gpu', 'npu')
SECONDS_PER_MEASURE = 2.0
TEMPERATURE_EVERY_S = 2.0       # the sensors are read this often while a chip is measured
MEASURE_LIMIT_SHARE = 0.75      # a measuring script starts no test past this share of its plugin timeout, so it answers (ADR-0020)
SENSOR_WAIT_S = 5.0             # past this, a stuck sensor is left behind when the chip measure ends
BYTES_PER_CHANNEL = 8                 # each listed RAM module is one 64-bit channel
SHARED_FRACTION = 0.5          # integrated GPU and NPU: Windows gives them up to half of the RAM

# operations per cycle per CPU core, by the best instruction set it has (dense; int8 = multiply and add)
OPS_CPU_INT8 = (('amx_int8', 2048), ('avx512_vnni', 256), ('avx_vnni', 128), ('avx2', 64), ('dotprod', 64), ('sse2', 16), ('neon', 16))
OPS_CPU_FP32 = (('avx512f', 64), ('fma', 32), ('avx', 16), ('neon', 16), ('sse', 8))
OPS_CPU_FP16 = (('amx_bf16', 1024), ('avx512_fp16', 128))     # without them, the CPU fp16 runs as fp32
EFFICIENT_CORE_FACTOR = 0.5        # the efficient core has half the vector width of the performance core (ADR-0009)


def _best(instruction_flags, table):
    return next((ops for name, ops in table if name in instruction_flags), None)


TOPS_DECIMALS = 2         # declared TOPS: two decimals, so a small chip (under 0.1 TOPS) does not round to zero


def declared_cpu(d):
    """the CPU arithmetic: physical cores × base clock × operations per cycle of the best instruction set (dense estimate)"""
    raw, instruction_set = d.get('raw') or {}, set(d.get('instructions') or [])
    cores, mhz = raw.get('core_count'), raw.get('base_clock_mhz')
    if raw.get('performance_core_count') and raw.get('efficient_core_count'):          # hybrid CPU: an efficient core counts as half
        cores = raw['performance_core_count'] + raw['efficient_core_count'] * EFFICIENT_CORE_FACTOR
    if not cores or not mhz: return {'declared_int8_tops': None, 'declared_fp16_tops': None}
    per_cycle = cores * mhz * 1e6 / 1e12
    i8, f32 = _best(instruction_set, OPS_CPU_INT8), _best(instruction_set, OPS_CPU_FP32)
    f16 = max(x for x in (_best(instruction_set, OPS_CPU_FP16), f32) if x) if (f32 or _best(instruction_set, OPS_CPU_FP16)) else None
    return {'declared_int8_tops': round(per_cycle * i8, TOPS_DECIMALS) if i8 else None,
            'declared_fp16_tops': round(per_cycle * f16, TOPS_DECIMALS) if f16 else None}


def ram_bandwidth(memory):
    """the theoretical RAM bandwidth: the speed of each module (MT/s) × 8 bytes, summed (each listed module is a channel)"""
    mods = [m for m in (memory or {}).get('modules') or [] if m.get('speed_mhz')]
    return round(sum(m['speed_mhz'] * 1e6 * BYTES_PER_CHANNEL for m in mods) / 1e9, 1) if mods else None


def _ai_memory(d, ram_mb):
    """the memory the chip uses for AI: the dedicated one (discrete card), the RAM (CPU) or the share of RAM the system gives (integrated, NPU)"""
    if d['type'] == 'cpu': return ram_mb
    if uses_ram(d):
        part = int(ram_mb * SHARED_FRACTION) if ram_mb else None
        return max(x for x in (d.get('memory_mb'), part) if x) if (d.get('memory_mb') or part) else None
    return d['memory_mb']


BANDWIDTH_SIZES_MB = (64, 128, 256, 512)   # ADR-0007
MEASURE_RAM_PER_MB = 10              # the RAM a measurement in the host needs per MB of matrix (OpenVINO 2026.5 on a CPU, 1024 MB: 9.3 GB; ADR-0014)
# the expected tokens/s of an LLM: generating each token reads all the weights once — tokens/s ≈ bandwidth ÷ weights.
# Sizes by parameter count (billions), with no model name; int4 = half a byte per parameter, plus 10% (scales, embeddings)
LLM_SIZES_BILLIONS = (0.5, 1, 1.5, 3, 7, 14, 32, 70, 120, 235, 405, 671)   # the ladder (ADR-0021)
LLM_BAND_SIZE = 3                    # each chip shows this many sizes: the largest that fit its memory (ADR-0021)
BYTES_PER_INT4_PARAMETER = 0.5
WEIGHTS_SLACK = 1.1
MEMORY_HEADROOM_MB = 1024            # the context (KV), the activations and the runtime: without this headroom the model does not run (ADR-0010)


def llm_key(billions):
    """the field of one size: 7 → llm_7b_int4_tok_s, 0.5 → llm_0_5b_int4_tok_s"""
    return f"llm_{f'{billions:g}'.replace('.', '_')}b_int4_tok_s"


def _weights_gb(billions): return billions * BYTES_PER_INT4_PARAMETER * WEIGHTS_SLACK


def _fits(billions, memory_size_mb):
    return bool(memory_size_mb) and _weights_gb(billions) * 1024 + MEMORY_HEADROOM_MB <= memory_size_mb


def llm_band(memory_size_mb):
    """the LLM_BAND_SIZE sizes of a chip: the largest that fit its memory (with the MEMORY_HEADROOM_MB headroom); with fewer that fit
    (or the memory unknown), the smallest of the ladder"""
    fitting = sum(1 for b in LLM_SIZES_BILLIONS if _fits(b, memory_size_mb))     # the ladder grows: the fitting sizes are its start
    end = max(fitting, LLM_BAND_SIZE)
    return LLM_SIZES_BILLIONS[end - LLM_BAND_SIZE:end]


def llm_tokens(bw_gb_s, memory_size_mb):
    """{'llm_<N>b_int4_tok_s': tokens/s ceiling} for each size of the chip's band (llm_band; the other sizes are absent): bandwidth ÷
    weight size in int4 (one user at a time, the whole model in the chip memory; programs reach ~60–85% of it; the prefill is not
    included). Does not fit in memory (with the MEMORY_HEADROOM_MB headroom) or no bandwidth: None"""
    return {llm_key(b): round(bw_gb_s / _weights_gb(b), 1) if bw_gb_s and _fits(b, memory_size_mb) else None
            for b in llm_band(memory_size_mb)}


def llm_columns(rows):
    """the LLM fields that some row has, in size order (one table column each)"""
    present = {k for r in rows for k in r}
    return [llm_key(b) for b in LLM_SIZES_BILLIONS if llm_key(b) in present]


def bandwidth_sizes(cache_mb, available_mb=None):
    """the sizes (MB) of the bandwidth matrix (several sizes, the best counts): only those at least twice the largest known
    cache (otherwise the best case would measure the cache, not the memory); if the cache exceeds all of them, a power of 2 above it.
    With the free RAM known, only the sizes whose measurement fits in it (MEASURE_RAM_PER_MB); none fits: [] (ADR-0014)"""
    floor = 2 * cache_mb if cache_mb else 0
    sizes = [t for t in BANDWIDTH_SIZES_MB if t >= floor] or [2 ** math.ceil(math.log2(floor))]
    return [t for t in sizes if available_mb is None or t * MEASURE_RAM_PER_MB <= available_mb]


def host_bandwidth_sizes(ctx, target):
    """the bandwidth sizes for a runtime that builds the matrices in the host RAM: (sizes, None), or (None, {'problem', 'hint'}) when
    not even the smallest fits in the free RAM (the measurement is not started; ADR-0014)"""
    cache_mb = getattr(ctx, 'cache_mb', lambda: None)()
    available_mb = (getattr(ctx, 'memory', lambda: None)() or {}).get('memory_available_mb')
    sizes = bandwidth_sizes(cache_mb, available_mb)
    if sizes: return sizes, None
    smallest = min(bandwidth_sizes(cache_mb))
    return None, {'problem': f'not enough free memory to measure on {target}: the smallest matrix above the processor cache is {smallest} MB '
                             f'and needs about {smallest * MEASURE_RAM_PER_MB} MB of RAM; {available_mb} MB free',
                  'hint': 'close programs to free memory and run it again'}


LARGEST_GPU_CACHE_MB = 128          # the largest last-level cache of a GPU (RX 6900: 128 MB Infinity Cache); DirectML and Vulkan do not report it


def gpu_bandwidth_sizes(ctx, target):
    """host_bandwidth_sizes kept to the sizes at least twice the largest GPU cache (a 64 MB matrix fits in the cache of a card and
    its 'bandwidth' would win); when none of those fits in the RAM, the largest that fits (ADR-0007, ADR-0015)"""
    sizes, no_room = host_bandwidth_sizes(ctx, target)
    if no_room: return None, no_room
    return [t for t in sizes if t >= 2 * LARGEST_GPU_CACHE_MB] or [max(sizes)], None


def _target(b): return b.get('index') if 'index' in b else b.get('device')


def _from_plugin(d, entries):
    """the plugin entry that describes the device (by backend and the device index or name in it)"""
    keys = [(b['name'], _target(b)) for b in d.get('backends') or []]
    return next((e for k in keys for e in entries if (e['backend'], e.get('index', e.get('device'))) == k), None)


def plugin_capabilities(ctx=None):
    out = []
    for _, mod in _backends.discover():
        if not hasattr(mod, 'capability'): continue
        try: out.extend(mod.capability(ctx) or [])
        except Exception: continue                                  # noqa: BLE001 — a plugin that breaks does not bring the reading down
    return out


RAM_BANDWIDTH_SOURCE = 'memory bandwidth: the system RAM (speed × 8 bytes per listed module)'


def declared(inv, plugins=None, ctx=None):
    """one row per CPU, GPU and NPU: the declared TOPS and bandwidth, the source of every declared number and the memory for AI"""
    entries = (plugins or (lambda: plugin_capabilities(ctx)))()
    ram = (inv.get('memory') or {}).get('memory_mb'); ram_bw = ram_bandwidth(inv.get('memory'))
    out = []
    for d in inv.get('devices') or []:
        if d['type'] not in AI_TYPES: continue
        e = _from_plugin(d, entries) or {}
        if d['type'] == 'cpu':
            e = {**declared_cpu(d), 'declared_source': 'estimate: physical cores × base clock × operations per cycle of its instruction sets'}
        bandwidth = e.get('declared_memory_bandwidth_gb_s') or (ram_bw if d['type'] == 'cpu' or d.get('shared_memory') or d['type'] == 'npu' else None)
        from_ram = bandwidth is not None and not e.get('declared_memory_bandwidth_gb_s')
        source = '; '.join(s for s in (e.get('declared_source'), RAM_BANDWIDTH_SOURCE if from_ram else None) if s) or None
        out.append({'device': d['id'], 'name': d.get('name'), 'declared_int8_tops': e.get('declared_int8_tops'),
                    'declared_fp16_tops': e.get('declared_fp16_tops'), 'declared_memory_bandwidth_gb_s': bandwidth,
                    'declared_source': source, 'memory_mb': _ai_memory(d, ram)})
    return out


def chip_score(r):
    """1000 × cube root of (compute/ref × bandwidth/ref × memory_axis); compute is the geometric mean of the int8 and fp16 that
    checked (only one: that one). Without measured compute, bandwidth or memory: None (nothing is made up)"""
    tops = [x for x in (r.get('int8_tops'), r.get('fp16_tops')) if x]
    if not tops or not r.get('memory_bandwidth_gb_s') or not r.get('memory_mb'): return None
    comp = math.prod(tops) ** (1 / len(tops))
    axes = (comp / REFERENCE['compute_tops'], r['memory_bandwidth_gb_s'] / REFERENCE['memory_bandwidth_gb_s'],
             memory_axis(r['memory_mb']))
    return round(REFERENCE['score'] * math.prod(axes) ** (1 / 3))


def uses_ram(d):
    """the chip uses the system RAM: an integrated GPU or a chip that does not report its own memory (the same criterion as the memory axis)"""
    return bool(d.get('shared_memory') or not d.get('memory_mb'))


def memory_domains(inv):
    """{device: memory domain}: CPU, integrated GPU and NPU share the RAM ('ram'); each dedicated card is its own domain"""
    return {d['id']: ('ram' if d['type'] in ('cpu', 'npu') or uses_ram(d) else d['id'])
            for d in inv.get('devices') or [] if d['type'] in AI_TYPES}


def machine_score(rows, domains=None):
    """the best chip (what a single task reaches) and the sum of what the machine sustains in parallel: per memory domain, the
    best chip of each (CPU, integrated GPU and NPU share the RAM and the bus: adding them would count the memory several times; ADR-0008).
    Without the domains, each chip is its own domain. The summed TOPS still add up all of them: compute runs in parallel"""
    def total(key):
        vals = [x[key] for x in rows if x.get(key)]
        return round(sum(vals), 2) if vals else None
    totals = {'total_int8_tops': total('int8_tops'), 'total_fp16_tops': total('fp16_tops'),           # the machine TOPS
              'declared_total_int8_tops': total('declared_int8_tops'), 'declared_total_fp16_tops': total('declared_fp16_tops')}
    scored = [x for x in rows if x.get('score') is not None]
    if not scored: return {'best_score': None, 'best_device': None, 'total_score': None, **totals}
    best = max(scored, key=lambda x: x['score'])
    by_domain = {}
    for x in scored:
        k = (domains or {}).get(x['device'], x['device'])
        by_domain[k] = max(by_domain.get(k, 0), x['score'])
    return {'best_score': best['score'], 'best_device': best['device'], 'total_score': sum(by_domain.values()), **totals}


def measure_limit_s(timeout_s):
    """the time limit a measuring script gets: past it no test starts, and the test in progress and the answer fit in the rest"""
    return round(timeout_s * MEASURE_LIMIT_SHARE)


def plugin_meters():
    return {name: mod.measure for name, mod in _backends.discover() if hasattr(mod, 'measure')}


def measuring_backends(d):
    """the backends whose plugin can measure this chip: its type is in MEASURED_TYPES (without it, every AI type) and, when the plugin
    has can_measure(d), the plugin accepts this chip (the vendor a runtime runs on is known only by its plugin)"""
    return [name for name, mod in _backends.discover() if hasattr(mod, 'measure') and d['type'] in getattr(mod, 'MEASURED_TYPES', AI_TYPES)
            and (not hasattr(mod, 'can_measure') or mod.can_measure(d))]


def plugin_measure_hints():
    """{backend: what to install so that backend can measure}: the plugin's measure_hint(device) when it has one (the hint depends
    on the chip), else its MEASURE_HINT (one text for every chip)"""
    return {name: getattr(mod, 'measure_hint', None) or mod.MEASURE_HINT for name, mod in _backends.discover()
            if hasattr(mod, 'measure') and getattr(mod, 'MEASURE_HINT', None)}


def _bandwidth_only_backends():
    """backends whose plugin measures no compute (MEASURES without int8 nor fp16: no TOPS and no score, such as Vulkan; ADR-0024)"""
    return {name for name, mod in _backends.discover() if hasattr(mod, 'measure') and getattr(mod, 'MEASURES', None) is not None
            and not {'int8', 'fp16'} & set(mod.MEASURES)}


def _hint_text(d, hints, names):
    """the measuring hints of these backends for the chip (hints: {backend: text or function of the device}), joined"""
    return '; or '.join(dict.fromkeys(h(d) if callable(h) else h for h in (hints[n] for n in names)))


def _compute_hint(d, hints, measured=()):
    """what gives TOPS and a score to a chip whose runtimes measure no compute (only bandwidth, such as Vulkan; ADR-0024): the
    measuring hint of the compute runtimes it lists that measured nothing, else the compute runtimes that can measure it; None
    when no runtime can"""
    bw_only = _bandwidth_only_backends()
    listed = [b['name'] for b in d.get('backends') or [] if b['name'] in hints and b['name'] not in bw_only and b['name'] not in measured]
    if listed: return 'for TOPS and score: ' + _hint_text(d, hints, listed)
    compute = [n for n in measuring_backends(d) if n not in bw_only]
    if not compute: return None
    backend = compute[0] if len(compute) == 1 else '<backend>'
    return (f"for TOPS and score, install {' or '.join(compute)} in a Python environment and point the library to it: "
            f'hw-ai-probe set backend-python {backend} <python> (or set python-search <folder>)')


def _no_runtime_hint(d, hints, backends=None):
    """what to do when no runtime measures the chip: the device hint (what to install for it); else what the runtimes it already
    lists need in order to measure (hints: {backend: text or function of the device}), plus what gives it TOPS and a score when
    those runtimes measure no compute (unless the run was limited with --backend); else the runtimes that can measure it.
    backends: only the runtimes the run was asked to use (None = all)"""
    if d.get('hint'): return d['hint']
    listed_names = [b['name'] for b in d.get('backends') or [] if b['name'] in hints and (not backends or b['name'] in backends)]
    if listed_names:
        text = _hint_text(d, hints, listed_names)
        compute = None if backends or not set(listed_names) <= _bandwidth_only_backends() else _compute_hint(d, hints)
        return f'{text}; {compute}' if compute else text
    found = measuring_backends(d); backend = found[0] if len(found) == 1 else '<backend>'
    return (f"install {' or '.join(found) or 'an AI runtime'} in a Python environment and point the library to it: "
            f'hw-ai-probe set backend-python {backend} <python> (or set python-search <folder>)')


MEASURES = ('int8_tops', 'fp16_tops', 'memory_bandwidth_gb_s')
CHECK_BY_TEST = {'int8_tops': 'int8', 'fp16_tops': 'fp16', 'memory_bandwidth_gb_s': 'bandwidth'}
EXTRAS = ('transfer_gb_s', 'compile_s', 'startup_s', 'release_s', 'memory_released', 'fp16_runs_as', 'int8_runs_as')
PRECISION_SPELLING = {'f16': 'fp16', 'f32': 'fp32', 'bf16': 'bf16', 'fp16': 'fp16', 'fp32': 'fp32', 'i8': 'int8', 'u8': 'int8', 'int8': 'int8'}   # the runtime spelling → the tests spelling
EMPTY_ROW = {**{k: None for k in MEASURES + EXTRAS}, 'backend': None, 'peak_temperature_c': None, 'peak_cpu_temperature_c': None}
TEST_FIELDS = ('test', 'precision', 'runs_as', 'throughput_tops', 'bandwidth_gb_s', 'latency_ms', 'error_pct', 'checked')


def _temperatures(inventory=None):
    from hw_ai_probe import usage
    return usage.temperatures(inventory=inventory)


def _power_profile():
    return power.profile()


def _celsius(x):
    """the reading as a finite number of degrees, or None (a sensor that answers 'n/a', NaN or nothing)"""
    v = x.get('temperature_c') if isinstance(x, dict) else None
    return v if isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v) else None


@contextlib.contextmanager
def _peaks(read, every_s=TEMPERATURE_EVERY_S, wait_s=SENSOR_WAIT_S, final=True):
    """{device: hottest reading} while the block runs: read before, every every_s and after (final); a read that fails or is not a
    number is skipped; a sensor stuck past wait_s is left behind, so it never holds the measure (the result is filled on leaving)"""
    peaks, result, lock, stop = {}, {}, threading.Lock(), threading.Event()
    def sample():
        try: readings = list(read() or [])
        except Exception: return                                      # noqa: BLE001 — a sensor that fails never stops the measure
        with lock:
            for x in readings:
                t = _celsius(x)
                if t is not None and x.get('device') is not None: peaks[x['device']] = max(peaks.get(x['device'], t), t)
    def loop():
        while not stop.wait(every_s): sample()
    watcher = threading.Thread(target=lambda: (sample(), loop()), daemon=True); watcher.start()
    try: yield result
    finally:
        stop.set(); watcher.join(wait_s)
        if final and not watcher.is_alive(): sample()
        with lock: result.update(peaks)


def _measure_all(d, ctx, meters, seconds, backends=None):
    """a card that runs on more than one runtime is measured by all of them: every runtime of the chip that can measure, in backend
    order; backends: only these runtimes (None = all)"""
    out = []
    for b in d.get('backends') or []:
        if backends and b['name'] not in backends: continue
        f = meters.get(b['name'])
        if f and b['name'] not in {x[0] for x in out}:
            m = f(ctx, _target(b), seconds)
            if m: out.append((b['name'], m))
    return out


NATIVE_ONLY = ('int8',)           # precisions a chip may lack: run emulated or not at all, they are left out, not failed (ADR-0017)


def _not_native(m, prec):
    """True when the runtime shows the chip does not run prec natively: it reports the measure emulated, or every test of prec either
    ran in another precision or gave no result (not available, did not compile); a test that ran and missed the tolerance is a failure"""
    if prec == 'int8' and PRECISION_SPELLING.get(m.get('int8_runs_as'), m.get('int8_runs_as')) not in (None, 'int8'): return True
    tests = [t for t in m.get('tests') or [] if t.get('precision') == prec]
    return bool(tests) and not any(t.get('checked') for t in tests) and all(
        (t.get('runs_as') not in (None, prec)) or t.get('error_pct') is None for t in tests)


def _from_runtime(base, backend, m):
    """the chip row with what a runtime measured (what did not check does not count)"""
    row = {**base, 'backend': backend}
    if m.get('problem'): return {**row, 'problem': m['problem'], 'hint': m.get('hint')}
    ok = m.get('checked') or {}
    row.update({k: m.get(k) for k in EXTRAS}, check=m.get('check'))
    row['fp16_runs_as'] = PRECISION_SPELLING.get(m.get('precision'), m.get('precision'))     # the same spelling as the tests
    row['int8_runs_as'] = PRECISION_SPELLING.get(m.get('int8_runs_as'), m.get('int8_runs_as'))
    if row['int8_runs_as'] not in (None, 'int8'):                     # int8 emulated in fp16/fp32 does not count
        ok = {**ok, 'int8': False}
        row['check'] = '; '.join(x for x in (row.get('check'), f"int8: emulated in {row['int8_runs_as']} (not counted)") if x)
    for k in MEASURES: row[k] = m.get(k) if ok.get(CHECK_BY_TEST[k]) else None
    missing = [p for p in NATIVE_ONLY if not ok.get(p) and _not_native(m, p)]
    if missing:
        row['check'] = '; '.join(x for x in (f"{', '.join(missing)}: not run natively by this chip with {backend} (left out, not a "
                                               f"failed check)", row.get('check')) if x)
    if m.get('measured') is not None:              # a runtime that takes only some measures: its plugin's MEASURES (Vulkan; ADR-0024)
        untried = [CHECK_BY_TEST[k] for k in MEASURES if CHECK_BY_TEST[k] not in m['measured']]
        missing += untried
        if untried:
            row['check'] = '; '.join(x for x in (f"{', '.join(untried)}: not measured by {backend} (it measures "
                                                   f"{', '.join(m['measured'])} only)", row.get('check')) if x)
    # every measure checked, or left out because the chip does not run it natively; a test that did not run also fails
    row['checked'] = any(ok.get(CHECK_BY_TEST[k]) for k in MEASURES) and all(
        ok.get(CHECK_BY_TEST[k]) or CHECK_BY_TEST[k] in missing for k in MEASURES)
    row['score'] = chip_score(row)
    return row


def measure(inv, ctx=None, devices=None, meters=None, declared_from=None, seconds=SECONDS_PER_MEASURE, power_source_fn=None,
            measure_hints=None, backends=None, power_profile_fn=None, temperatures_fn=None):
    """measures each chip with every runtime of it that can measure and keeps, in order: a result with a score, then one with
    checked compute, then the fully checked one (a partial one loses, even with a higher score), then the highest score; joins the
    declared values and the score. backends: only these runtimes measure, and a chip without any of them is left out (None = all);
    measure_hints: {backend: what to install, a text or a function of the device} for a chip none of whose runtimes could measure
    (None = plugin_measure_hints()); temperatures_fn: the sensors read while each chip is measured
    ([{'device', 'temperature_c'}]; None = usage.temperatures with this inventory)"""
    t0 = time.perf_counter()
    meters = meters if meters is not None else plugin_meters()
    hints = measure_hints if measure_hints is not None else plugin_measure_hints()
    decl = {x['device']: x for x in (declared_from or (lambda i: declared(i, ctx=ctx)))(inv)}
    ram = (inv.get('memory') or {}).get('memory_mb')
    rows, tests = [], []
    read_temperatures = temperatures_fn or (lambda: _temperatures(inv))
    cpu_ids = [x['id'] for x in inv.get('devices') or [] if x['type'] == 'cpu']
    for d in inv.get('devices') or []:
        if d['type'] not in AI_TYPES or (devices and d['id'] not in devices): continue
        if backends and not any(b['name'] in backends for b in d.get('backends') or []): continue     # excluded, not missing
        base = decl.get(d['id']) or {'device': d['id'], 'name': d.get('name'), 'declared_int8_tops': None, 'declared_fp16_tops': None,
                                     'declared_memory_bandwidth_gb_s': None, 'declared_source': None, 'memory_mb': _ai_memory(d, ram)}
        empty = {**base, **EMPTY_ROW, **llm_tokens(None, base.get('memory_mb')),       # the band by memory; the values need a bandwidth
                 'score': None, 'checked': False, 'check': None, 'problem': None, 'hint': None}
        runnable = any(meters.get(b['name']) and (not backends or b['name'] in backends) for b in d.get('backends') or [])
        with (_peaks(read_temperatures) if runnable else contextlib.nullcontext({})) as peaks:     # no runtime: nothing measured, no reading
            measures = _measure_all(d, ctx, meters, seconds, backends)
        cpu_peaks = [peaks[i] for i in cpu_ids if i in peaks]
        heat = {'peak_temperature_c': peaks.get(d['id']), 'peak_cpu_temperature_c': max(cpu_peaks) if cpu_peaks else None}
        empty.update(heat)
        if not measures:
            rows.append({**empty, 'problem': 'no AI runtime that can measure this device', 'hint': _no_runtime_hint(d, hints, backends)})
            continue
        candidates = [_from_runtime(empty, b, m) for b, m in measures]
        # a runtime with a score beats one without; then one with checked compute (TOPS) beats one that measured none (Vulkan,
        # ADR-0024); then the fully checked runtime beats a partial one, even with a higher score; then, the highest score
        chosen = max(candidates, key=lambda x: (x['score'] is not None, bool(x.get('int8_tops') or x.get('fp16_tops')), x['checked'],
                                                x['score'] or 0))
        others = [f"{x['backend']}: {x['problem']}" for x in candidates if x is not chosen and x.get('problem')]
        if others: chosen['check'] = '; '.join([*([chosen['check']] if chosen.get('check') else []), *others])
        if not backends and not chosen.get('problem') and chosen['backend'] in _bandwidth_only_backends():   # measured, no compute: what gives TOPS
            chosen['hint'] = _compute_hint(d, hints, measured={b for b, _ in measures})
        bandwidths = [chosen.get('memory_bandwidth_gb_s')] + [t.get('bandwidth_gb_s') for b, m in measures if b == chosen['backend']
                                                             for t in m.get('tests') or [] if t.get('checked') and t.get('bandwidth_gb_s')]
        chosen.update(llm_tokens(max((x for x in bandwidths if x), default=None), chosen.get('memory_mb')))
        rows.append(chosen)
        tests += [{'device': d['id'], 'backend': b, **{k: t.get(k) for k in TEST_FIELDS}} for b, m in measures for t in m.get('tests') or []]
    measures = [x for x in rows if x['backend']]
    profile = (power_profile_fn or _power_profile)()                  # the plan the clocks followed (ADR-0018)
    return {'benchmark': 'ai', 'reference': dict(REFERENCE), 'devices': rows, 'tests': tests, 'machine': machine_score(rows, memory_domains(inv)),
            'elapsed_s': round(time.perf_counter() - t0, 1), 'power_source': (power_source_fn or power.source)(),
            'power_profile': profile[0] if profile else None, 'power_profile_source': profile[1] if profile else None, 'checked': bool(measures) and all(x['checked'] for x in measures)}
