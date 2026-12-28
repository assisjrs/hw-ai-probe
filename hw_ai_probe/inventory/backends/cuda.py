"""CUDA: asks nvidia-smi (without it, the plugin vanishes). Gives name, memory, driver and compute capability; the precisions come from it."""
import functools, ntpath, os, platform, re, subprocess

NAME = 'cuda'
OLD_DRIVER_SMI = ('NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')    # under Program Files: drivers before the DCH ones (e.g. 369.09) put it here, outside PATH
INDEXED = True                            # it finds a card by its index: without one, it cannot tell which card to run on
MEASURED_TYPES = ('gpu',)                 # run benchmark ai: the cards CUDA sees
JOBS = {'load': '_load_cuda.py', 'vram': '_vram_cuda.py', 'image': '_image_cuda.py'}   # the other benchmarks: the script of each job
MODULE = 'torch'                  # the module that measures (the inventory only needs nvidia-smi)
MEASURE_HINT = ('install PyTorch with CUDA in a Python environment (a build that still supports the card: e.g. pip install torch '
                '--index-url https://download.pytorch.org/whl/cu126), then: hw-ai-probe set backend-python cuda <that python>')
MIN_PYTORCH_CAPABILITY = (5, 0)    # the oldest compute capability the current PyTorch builds run on (cu126 starts at sm_50)
CAPABILITY_FIELD = ',compute_cap'
FIELDS = f'index,name,memory.total,driver_version{CAPABILITY_FIELD},pci.bus_id'
MIN_PRECISION = {'fp16': (5, 3), 'int8': (6, 1), 'bf16': (8, 0), 'fp8': (8, 9)}
PRECISION_ORDER = ('fp32', 'fp16', 'bf16', 'int8', 'fp8')


def _capability(text):
    try: a, b = text.strip().split('.'); return int(a), int(b)
    except (ValueError, AttributeError): return None


def _sm(cap):
    """the instruction name of a compute capability: (3, 5) → 'sm_35', (12, 0) → 'sm_120'"""
    return f'sm_{cap[0]}{cap[1]}'


def _sm_capability(instructions):
    """the compute capability from the device's sm_XY instruction (the minor is the last digit), or None"""
    sm = next((i for i in instructions or [] if i.startswith('sm_') and i[3:].isdigit() and len(i) > 4), None)
    return _capability(f'{sm[3:-1]}.{sm[-1]}') if sm else None


def _precisions(cap):
    ok = {'fp32'} | ({p for p, minimum in MIN_PRECISION.items() if cap >= minimum} if cap else set())
    return [p for p in PRECISION_ORDER if p in ok]


def _query(ctx, exe, fields):
    return ctx.run_cmd([exe, f'--query-gpu={fields}', '--format=csv,noheader,nounits'], 30)


PCI_VENDOR = '10de'


def _is_nvidia(d):
    if d.get('vendor'): return 'nvidia' in d['vendor'].lower()
    model = (d.get('model') or '').lower()
    return model.startswith(f'pci:{PCI_VENDOR}:') or 'nvidia' in (d.get('name') or '').lower()


def hint(d):
    """an NVIDIA GPU without a backend: the driver is missing (it is what brings nvidia-smi)"""
    return 'install the NVIDIA driver (it brings nvidia-smi)' if d['type'] == 'gpu' and _is_nvidia(d) else None


def measure_hint(d):
    """what to install so CUDA can measure this card: MEASURE_HINT, except for a card older than the current PyTorch builds
    (compute capability below MIN_PYTORCH_CAPABILITY, from its sm_XY instruction), where no build to install exists: it says so
    and points to the other runtimes the card lists, if any"""
    cap = _sm_capability(d.get('instructions'))
    if not cap or cap >= MIN_PYTORCH_CAPABILITY: return MEASURE_HINT
    text = (f'the current PyTorch builds need compute capability {MIN_PYTORCH_CAPABILITY[0]}.{MIN_PYTORCH_CAPABILITY[1]} or newer '
            f'and this card is {_sm(cap)}: no PyTorch build to install measures it with CUDA')
    from hw_ai_probe.inventory import backends                          # here: that package imports this plugin
    others = [b['name'] for b in backends.usable(d) if b['name'] != NAME]
    if not others: return text
    device = d.get('id') or '<device>'
    return text + '; measure it with ' + ' or '.join(f'hw-ai-probe run benchmark ai {device} --backend {o}' for o in others)


def can_measure(d):
    """CUDA runs only on NVIDIA GPUs"""
    return d['type'] == 'gpu' and _is_nvidia(d)


def _smi_path(find, system):
    """nvidia-smi: on PATH or in System32 (find); on Windows also in the folder of older drivers. None when it is nowhere"""
    found = find('nvidia-smi')
    if found or system != 'Windows': return found
    program_files = os.environ.get('ProgramW6432') or os.environ.get('ProgramFiles') or 'C:\\Program Files'   # the 64-bit one, even from a 32-bit Python
    return find(os.path.join(program_files, *OLD_DRIVER_SMI))


def detect(ctx, attributes=None):
    """the cards nvidia-smi lists; attributes: the driver API reading (None = _driver_attributes), used only when this nvidia-smi
    has no compute_cap field (old drivers), for the compute capability"""
    exe = _smi_path(ctx.find, ctx.system)
    if not exe: return None
    output, with_cap = _query(ctx, exe, FIELDS), True
    driver_caps = []
    if not output:                                                          # old drivers have no compute_cap: the driver API has it
        output, with_cap = _query(ctx, exe, FIELDS.replace(CAPABILITY_FIELD, '')), False
        driver_caps = [(a.get(ATTRIBUTES['cc_major']), a.get(ATTRIBUTES['cc_minor'])) for a in _by_pci((attributes or _driver_attributes)() or {})]
    out = []
    for row in (output or '').splitlines():
        p = [x.strip() for x in row.split(',')]
        try: index, memory = int(p[0]), int(float(p[2]))
        except (ValueError, IndexError): continue
        if len(p) < 4: continue
        cap = _capability(p[4]) if with_cap and len(p) > 4 else None
        if not with_cap and index < len(driver_caps) and None not in driver_caps[index]: cap = driver_caps[index]
        slot = p[5 if with_cap else 4:][:1]
        out.append({'type': 'gpu', 'name': p[1], 'vendor': 'NVIDIA', 'pci_slot': _slot(slot[0]) if slot else None, 'memory_mb': memory, 'driver_version': p[3],
                    'instructions': [_sm(cap)] if cap else [], 'precisions': _precisions(cap),
                    'backend': {'name': 'cuda', 'index': index}})
    return out or None


# live usage; the core asks through hw_ai_probe.gpu_usage
def _num(s):
    try: return int(float(s))
    except ValueError: return None           # '[N/A]' on Windows WDDM: no per-process memory

def _slot(bus_id):
    """the PCI address of nvidia-smi ('00000000:01:00.0', with 8 digits of domain) written like the one of the inventory, or None"""
    m = re.fullmatch(r'([0-9a-f]{4,8})(:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])', bus_id.lower())
    return f'{int(m.group(1), 16):04x}{m.group(2)}' if m else None

def _smi(query):
    """the nvidia-smi rows for a live query (--query-gpu=… or --query-compute-apps=…), already split; without it, [].
    The same nvidia-smi as the inventory; not found, the bare name (the call fails and the reading is empty)"""
    from hw_ai_probe.inventory import common
    exe = _smi_path(common._default_find, platform.system()) or 'nvidia-smi'
    try: output = subprocess.run([exe, query, '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError): return []
    return [[x.strip() for x in l.split(',')] for l in (output or '').strip().splitlines()]


def device_usage():
    """the usage now of each NVIDIA card, by CUDA index (for get usage outside Windows):
    [{'backend': 'cuda', 'index', 'name', 'utilization_pct', 'memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz',
    'pci_slot'}]; without nvidia-smi, []"""
    out = []
    for c in _smi('--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.gr,pci.bus_id'):
        if len(c) >= 7 and c[0].isdigit():
            pct = _num(c[2])
            out.append({'backend': 'cuda', 'index': int(c[0]), 'name': c[1], 'utilization_pct': float(pct) if pct is not None else None,
                        'memory_used_mb': _num(c[3]), 'memory_mb': _num(c[4]), 'temperature_c': _num(c[5]), 'clock_mhz': _num(c[6]),
                        'pci_slot': _slot(c[7]) if len(c) > 7 else None})
    return out


def usage_data():
    """the NVIDIA GPU now, through nvidia-smi (for hw_ai_probe.gpu_usage): {'processes': [{'pid', 'memory_used_mb' (None on Windows WDDM), 'name',
    'backend', 'index'}], 'memory_used_mb', 'memory_mb', 'utilization_pct' (the usage % of the compute engine)}. The processes are of every card:
    index is the CUDA index of the card of each one, found by its uuid (None when nvidia-smi does not list that card), and a process in two
    cards comes twice. The memory and the usage are of the first card;
    without nvidia-smi, an empty card. No cache and no file: sharing the reading between processes is up to the program that uses the library."""
    v = {'processes': [], 'memory_used_mb': 0, 'memory_mb': 0, 'utilization_pct': 0}
    apps = _smi('--query-compute-apps=pid,used_memory,gpu_uuid,process_name')
    g = _smi('--query-gpu=memory.used,memory.total,utilization.gpu,index,uuid')
    index_of = {c[4]: int(c[3]) for c in g if len(c) >= 5 and c[3].isdigit()}
    for c in apps:
        if len(c) >= 3 and c[0].isdigit():
            v['processes'].append({'pid': int(c[0]), 'memory_used_mb': _num(c[1]), 'name': ntpath.basename(c[3]) if len(c) > 3 else '?',   # ntpath splits on backslash and slash, on any OS
                                   'backend': NAME, 'index': index_of.get(c[2])})
    if g: v['memory_used_mb'], v['memory_mb'], v['utilization_pct'] = ([_num(x) or 0 for x in g[0]] + [0, 0, 0])[:3]
    return v


# ---------------- the AI capability (declared by the driver, no dependency; measured by PyTorch, if present) ----------------
# dense operations per cycle per SM, by architecture (compute capability): (int8, fp16 on the tensor cores; without them, the core rate)
# 3.x (Kepler) and 5.0 and 5.2 (Maxwell) have no fp16 arithmetic nor int8 dot product: the fp16 runs as fp32 (192 or 128 cores × 2)
# and the int8 is unknown; 5.3 (Tegra X1) does fp16 at twice fp32; 6.1 (consumer Pascal) does native fp16 at 1/64 of fp32 (4 per
# cycle per SM; PyTorch in half uses this rate); 10.0 (datacenter Blackwell, B200: ~2.25 PFLOPS dense fp16 on 148 SMs) is also in the table
RATE_PER_SM = {(3, 0): (None, 384), (3, 2): (None, 384), (3, 5): (None, 384), (3, 7): (None, 384), (5, 0): (None, 256), (5, 2): (None, 256), (5, 3): (None, 512), (6, 0): (None, 256), (6, 1): (1024, 4), (7, 0): (512, 1024), (7, 2): (512, 1024), (7, 5): (2048, 1024),
               (8, 0): (4096, 2048), (8, 6): (2048, 1024), (8, 7): (2048, 1024), (8, 9): (2048, 1024), (9, 0): (8192, 4096),
               (10, 0): (16384, 8192), (12, 0): (2048, 1024)}
# 7.5 is also Turing without tensor cores (TU116, TU117: GeForce GTX 16xx, MX450, MX550, T400 to T2000), at most 24 SMs; every Turing
# with them (TU102, TU104, TU106: RTX 20xx, T4, Quadro RTX) has 30 or more. Without them: the 64 cores per SM, fp16 at twice fp32
# and int8 by the 4-way dot product
TURING = (7, 5)
TURING_TENSOR_CORE_MIN_SM = 30
RATE_WITHOUT_TENSOR_CORES = (512, 256)
ATTRIBUTES = {'sm': 16, 'clock_khz': 13, 'memory_khz': 36, 'bus_bits': 37, 'cc_major': 75, 'cc_minor': 76,
              'pci_domain': 50, 'pci_bus': 33, 'pci_device': 34}
MEASURE_TIME_S = 600
TORCH_PROBE = 'import json, torch; print(json.dumps({"cuda": torch.cuda.is_available()}))'


def _load_driver():
    """the driver API library (nvcuda.dll / libcuda.so.1, which come with the driver), or None"""
    import ctypes
    try: return ctypes.WinDLL('nvcuda.dll') if os.name == 'nt' else ctypes.CDLL('libcuda.so.1')
    except OSError: return None


@functools.lru_cache(maxsize=1)
def _driver_attributes():
    """{index: {attribute: value}} through the driver API; without a driver, {}. Read once per process: on a hybrid laptop the
    card powers down a few seconds after cuInit and the clock attributes then fail (CUDA_ERROR_UNKNOWN, GT 740M with driver
    425.31); the attributes are fixed, so the first reading serves the rest"""
    import ctypes
    lib = _load_driver()
    if lib is None: return {}
    I, PI = ctypes.c_int, ctypes.POINTER(ctypes.c_int)                             # the driver API signatures
    for name, args in (('cuInit', [ctypes.c_uint]), ('cuDeviceGetCount', [PI]), ('cuDeviceGet', [PI, I]), ('cuDeviceGetAttribute', [PI, I, I])):
        f = getattr(lib, name); f.argtypes = args; f.restype = I
    if lib.cuInit(0) != 0: return {}
    n = ctypes.c_int(); lib.cuDeviceGetCount(ctypes.byref(n)); out = {}
    for i in range(n.value):
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), i) != 0: continue
        out[i] = {}
        for k in ATTRIBUTES.values():
            v = ctypes.c_int()
            if lib.cuDeviceGetAttribute(ctypes.byref(v), k, dev) == 0: out[i][k] = v.value
    return out


def _by_pci(read_values):
    """the driver API reading ({driver index: attributes}) in PCI order: the driver numbers the fastest card first, nvidia-smi (the
    inventory index) numbers by PCI order"""
    pci = lambda pair: tuple(pair[1].get(ATTRIBUTES[k], -1) for k in ('pci_domain', 'pci_bus', 'pci_device')) + (pair[0],)
    return [a for _, a in sorted(read_values.items(), key=pci)]


def capability(ctx, attributes=None):
    """the declared dense TOPS (SMs × clock × the per-SM rate of the architecture) and the bandwidth (2 × memory clock × bus)"""
    from hw_ai_probe.ai import TOPS_DECIMALS
    out = []
    for i, a in enumerate(_by_pci((attributes or _driver_attributes)() or {})):
        cc = (a.get(ATTRIBUTES['cc_major']), a.get(ATTRIBUTES['cc_minor'])); sm = a.get(ATTRIBUTES['sm']) or 0
        without_tensor_cores = cc == TURING and 0 < sm < TURING_TENSOR_CORE_MIN_SM
        rate = RATE_WITHOUT_TENSOR_CORES if without_tensor_cores else RATE_PER_SM.get(cc)
        cycles = sm * (a.get(ATTRIBUTES['clock_khz']) or 0) * 1e3 / 1e12
        mem, bus = a.get(ATTRIBUTES['memory_khz']), a.get(ATTRIBUTES['bus_bits'])
        out.append({'backend': NAME, 'index': i,
                    'declared_int8_tops': round(cycles * rate[0], TOPS_DECIMALS) if rate and rate[0] and cycles else None,
                    'declared_fp16_tops': round(cycles * rate[1], TOPS_DECIMALS) if rate and cycles else None,
                    'declared_memory_bandwidth_gb_s': round(2 * mem * 1e3 * bus / 8 / 1e9, 1) if mem and bus else None,
                    'declared_source': f'driver: SM count × clock × the per-SM dense rate of compute capability {cc[0]}.{cc[1]}'
                                       + (' without tensor cores' if without_tensor_cores else '')})
    return out


def measure(ctx, target, seconds):
    """measures the card in the Python that has PyTorch with CUDA (_measure_cuda.py); without it, None (another backend tries, or the row says what to do)"""
    py = ctx.python_for(NAME, MODULE, accepts=(TORCH_PROBE, lambda d: bool(d.get('cuda'))))
    if not py: return None
    import json
    script = os.path.join(os.path.dirname(__file__), '_measure_cuda.py')
    from hw_ai_probe import ai
    sizes = ','.join(str(t) for t in ai.BANDWIDTH_SIZES_MB)   # the whole list: the card filters by its own L2, not by the CPU cache
    output = ctx.run_cmd([py, '-I', script, str(target), str(seconds), sizes, str(ai.measure_limit_s(MEASURE_TIME_S))], MEASURE_TIME_S)   # -I: without the plugins folder on the path
    try: m = json.loads((output or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return {'problem': 'the CUDA measurement gave no answer (timeout or crash)', 'hint': 'run it again; '
                                             'if it repeats, check the driver and the PyTorch build (torch.cuda.is_available())'}
    return _fp16_as_run(m) if isinstance(m, dict) else m


def _fp16_as_run(m):
    """a card below MIN_PRECISION['fp16'] has no fp16 arithmetic: what the script measured in fp16 ran in fp32 (the fp32 rate)"""
    cap = m.pop('compute_capability', None)
    if not cap or tuple(cap) >= MIN_PRECISION['fp16']: return m
    m['precision'] = 'f32'
    for t in m.get('tests') or []:
        if t.get('precision') == 'fp16' and t.get('runs_as') == 'fp16': t['runs_as'] = 'fp32'
    return m


def job_command(ctx, target, job, args):
    """the command that runs one of the JOBS on this card in the Python that has PyTorch with CUDA, or None without one"""
    py = ctx.python_for(NAME, MODULE, accepts=(TORCH_PROBE, lambda d: bool(d.get('cuda'))))
    return [py, '-I', os.path.join(os.path.dirname(__file__), JOBS[job]), str(target), *args] if py else None
