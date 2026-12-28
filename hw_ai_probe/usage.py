"""The current usage of each accelerator and of RAM. Stateless and dependency-free.

  read() -> [{'device', 'name', 'utilization_pct', 'memory_used_mb', 'shared_memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz',
          'commit_available_mb', 'commit_limit_mb'…}]: RAM first ('memory', the only row with the commit numbers), the CPU ('cpu.0'), then each GPU and NPU with the generic id (gpu.0..., npu.0...); whatever the system does not say is null
Windows: the GPU performance counters (the same ones Task Manager uses; they cover the integrated GPU and the NPU), matched to
DXGI by LUID (the name and the dedicated memory); an adapter's usage is that of its busiest engine (the sum of the processes on each engine);
the NPU is the adapter with a 'neural' engine. The ids follow the inventory rule (within the type, most dedicated memory first; the
integrated one counts as zero; a tie goes by PCI address). The counters come through the PDH API with English names (PdhAddEnglishCounter: they work in any Windows
language; Get-Counter failed on a Portuguese Windows); the CPU (usage, clock = frequency x % performance, temperature = the hottest
ACPI thermal zone, when there is one); the GPUs' temperature and clock come from the plugins (matched by PCI address, else by name), and so does the
usage when it is higher: the counters may have no engine for CUDA. Linux: the CPU from
/proc/stat, cpufreq and hwmon; each GPU/NPU of the inventory with the usage from the plugins. macOS: only the RAM (sysctl and vm_stat) and
what the plugins read. system_memory() is the RAM and the commit alone, free_for_programs_mb() what still fits. The programs in each chip: device_processes.read()."""
import ctypes, functools, os, platform, re, time

from hw_ai_probe.inventory import common, dxcore as _dxcore, dxgi as _dxgi

MB = 1048576
INTEGRATED_MB = 512                     # as in the inventory: less dedicated memory than this (with shared memory) is integrated
COUNTERS = (r'\GPU Engine(*)\Utilization Percentage', r'\GPU Adapter Memory(*)\Dedicated Usage', r'\GPU Adapter Memory(*)\Shared Usage',
              r'\Processor Information(_Total)\Processor Frequency', r'\Processor Information(_Total)\% Processor Performance',
              r'\Processor Information(_Total)\% Processor Utility', r'\Thermal Zone Information(*)\Temperature')
COUNTERS_WINDOW_S = 0.5          # rate counters (usage, performance) need two samples with an interval between them
STAT_WINDOW_S = 0.2                # Linux: two reads of /proc/stat
KELVIN = 273.15
VM_STAT_AVAILABLE = ('Pages free', 'Pages inactive', 'Pages speculative')   # macOS: what a new program can take without swapping
CPU_SENSORS = ('coretemp', 'k10temp', 'zenpower', 'cpu_thermal', 'x86_pkg_temp', 'soc_thermal', 'cpu-thermal')
NO_SENSORS = {'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None}   # + the current PCIe link
NO_COMMIT = {'commit_available_mb': None, 'commit_limit_mb': None}           # every row but the memory one, and a system without this limit
NO_MEMORY = {'memory_mb': None, 'memory_available_mb': None, **NO_COMMIT}
STRICT_OVERCOMMIT = '2'          # Linux, vm.overcommit_memory: the only mode where the kernel refuses to promise past CommitLimit
PDH_MORE_DATA = 0x800007D2
PDH_FMT_DOUBLE = 0x200
PDH_ATTEMPTS = 3                 # the per-process instances change between sizing the buffer and reading


def _pdh():
    """pdh.dll with the signature of each function (32 and 64 bit: handles and DWORD_PTR have the pointer size)"""
    from ctypes import wintypes
    pdh = ctypes.WinDLL('pdh'); H = wintypes.HANDLE
    for func_name, args in (('PdhOpenQueryW', [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(H)]),
                       ('PdhAddEnglishCounterW', [H, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(H)]),
                       ('PdhCollectQueryData', [H]), ('PdhCloseQuery', [H]),
                       ('PdhGetFormattedCounterArrayW', [H, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p])):
        f = getattr(pdh, func_name); f.argtypes = args; f.restype = ctypes.c_long
    return pdh


def _pdh_array(pdh, h):
    """the buffer and item count of a counter with (*); if the instances changed between sizing and reading, size and read again"""
    from ctypes import wintypes
    for _ in range(PDH_ATTEMPTS):
        size, n = wintypes.DWORD(0), wintypes.DWORD(0)
        pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(n), None)
        if not size.value: return None
        buf = ctypes.create_string_buffer(size.value)
        r = pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(n), ctypes.cast(buf, ctypes.c_void_p)) & 0xFFFFFFFF
        if r == 0: return buf, n.value
        if r != PDH_MORE_DATA: return None
    return None


def pdh_counters(paths=COUNTERS):
    """the samples [{'c': the counter, 'i': the instance, 'v': the value}] from the PDH API, with English names (any language).
    'c' is only the last part of the path: two paths that end alike go in separate calls"""
    from ctypes import wintypes
    class _Value(ctypes.Structure): _fields_ = [('status', wintypes.DWORD), ('value', ctypes.c_double)]
    class _Item(ctypes.Structure): _fields_ = [('name', wintypes.LPWSTR), ('v', _Value)]
    try: pdh = _pdh()
    except (AttributeError, OSError): return []
    q = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)) != 0: return []
    try:
        hs = {}
        for c in paths:
            h = ctypes.c_void_p()
            if pdh.PdhAddEnglishCounterW(q, c, 0, ctypes.byref(h)) == 0: hs[c.split('\\')[-1].lower()] = h
        pdh.PdhCollectQueryData(q); time.sleep(COUNTERS_WINDOW_S); pdh.PdhCollectQueryData(q)
        out = []
        for counter, h in hs.items():
            array = _pdh_array(pdh, h)
            if not array: continue
            buf, n = array
            entries = ctypes.cast(buf, ctypes.POINTER(_Item))
            out += [{'c': counter, 'i': (entries[k].name or '').lower(), 'v': entries[k].v.value} for k in range(n) if entries[k].v.status in (0, 1)]
        return out
    finally: pdh.PdhCloseQuery(q)


def windows_cpu(samples):
    """the CPU usage, clock (frequency x % performance) and temperature (the hottest thermal zone) from the samples"""
    def v(c): return next((a['v'] for a in samples or [] if a.get('c') == c and a.get('i') == '_total'), None)
    freq, perf, util = v('processor frequency'), v('% processor performance'), v('% processor utility')
    zones = [a['v'] for a in samples or [] if a.get('c') == 'temperature' and a.get('v')]
    return {'utilization_pct': round(min(100.0, util), 1) if util is not None else None,
            'clock_mhz': round(freq * perf / 100) if freq and perf else None,
            'temperature_c': round(max(zones) - KELVIN, 1) if zones else None}


def _number(filepath, scale=1):
    try:
        with open(filepath, encoding='utf-8') as f: return int(f.read().split()[0]) / scale
    except (OSError, ValueError, IndexError): return None


def linux_cpu(root='/', read_stat=None):
    """the usage (two reads of /proc/stat), the clock (the cpufreq average) and the temperature (the CPU sensor in hwmon)"""
    real = read_stat is None
    def _stat():
        with open(os.path.join(root, 'proc', 'stat'), encoding='utf-8') as f: return f.readline()
    read_line = read_stat or _stat
    util = None
    try:
        a = [int(x) for x in read_line().split()[1:9]]                  # guest and guest_nice are already included in user and nice
        if real: time.sleep(STAT_WINDOW_S)
        b = [int(x) for x in read_line().split()[1:9]]
        total, idle = sum(b) - sum(a), (b[3] + b[4]) - (a[3] + a[4])
        util = round(100 * (1 - idle / total), 1) if total > 0 else None
    except (OSError, ValueError, IndexError): pass
    base = os.path.join(root, 'sys', 'devices', 'system', 'cpu')
    try: cores = [d for d in os.listdir(base) if re.fullmatch(r'cpu\d+', d)]
    except OSError: cores = []
    clocks = [c for c in (_number(os.path.join(base, d, 'cpufreq', 'scaling_cur_freq'), 1000) for d in cores) if c]
    return {'utilization_pct': util, 'clock_mhz': round(sum(clocks) / len(clocks)) if clocks else None,
            'temperature_c': linux_cpu_temperature(root)}


def linux_cpu_temperature(root='/'):
    """the hottest reading of the CPU sensors in hwmon (CPU_SENSORS), in °C, or None"""
    temps = []
    hw = os.path.join(root, 'sys', 'class', 'hwmon')
    try: sensors = os.listdir(hw)
    except OSError: sensors = []
    for sensor in sensors:
        try:
            with open(os.path.join(hw, sensor, 'name'), encoding='utf-8') as f: sensor_name = f.read().strip()
        except OSError: continue
        if sensor_name not in CPU_SENSORS: continue
        temps += [t for t in (_number(os.path.join(hw, sensor, a), 1000) for a in os.listdir(os.path.join(hw, sensor)) if re.fullmatch(r'temp\d+_input', a)) if t]
    return round(max(temps), 1) if temps else None


def _windows_cpu_name():
    return common._default_registry(r'HARDWARE\DESCRIPTION\System\CentralProcessor\0', 'ProcessorNameString')


def _cpu_row(c, name):
    return {'device': 'cpu.0', 'name': (name or '').strip() or None, 'utilization_pct': c.get('utilization_pct'), 'memory_used_mb': None,
            'shared_memory_used_mb': None, 'memory_mb': None, 'temperature_c': c.get('temperature_c'), 'clock_mhz': c.get('clock_mhz'),
            'pcie_generation': None, 'pcie_lane_count': None, **NO_COMMIT}
LUID = re.compile(r'luid_(0x[0-9a-f]+_0x[0-9a-f]+)', re.I)
_ENGINE = re.compile(r'(phys_\d+_eng_\d+)_engtype_(\w*)', re.I)


def adapters(samples):
    """{luid: {utilization_pct, memory_used_mb, shared_memory_used_mb, neural}} from the counter samples"""
    engines, out = {}, {}
    for a in samples or []:
        m = LUID.search(a.get('i') or '')
        if not m: continue
        luid = m.group(1).lower(); x = out.setdefault(luid, {'utilization_pct': 0.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 0, 'neural': False})
        c, v = (a.get('c') or '').lower(), a.get('v') or 0
        if c == 'utilization percentage':
            e = _ENGINE.search(a['i'])
            if e:
                key = (luid, e.group(1)); engines[key] = engines.get(key, 0.0) + v
                if e.group(2).lower() == 'neural': x['neural'] = True
        elif c == 'dedicated usage': x['memory_used_mb'] = round(v / MB)
        elif c == 'shared usage': x['shared_memory_used_mb'] = round(v / MB)
    for (luid, _), v in engines.items(): out[luid]['utilization_pct'] = round(min(100.0, max(out[luid]['utilization_pct'], v)), 1)
    return out


EMPTY = {'utilization_pct': None, 'memory_used_mb': None, 'shared_memory_used_mb': None, 'neural': False}   # no counter: unknown


def _ordered(adapt, dxgi_adapters, core):
    """(the DXGI adapters of the GPUs, the LUIDs of the NPUs), each in the order of its ids; core: {luid: the DXCore adapter}"""
    from hw_ai_probe.inventory.windows import integrated
    by_luid = _by_luid(a for a in dxgi_adapters or [] if not a.get('software'))
    gpus = sorted(by_luid.values(), key=lambda a: (-(0 if integrated(a, core) else (a.get('dedicated_mb') or 0)), common.pci_order(a.get('pci_slot')), a.get('index', 0)))
    software = _by_luid(a for a in dxgi_adapters or [] if a.get('software'))
    return gpus, sorted(l for l, x in adapt.items() if x['neural'] and l not in by_luid and l not in software)


def _by_luid(adapters): return {(x.get('luid') or '').lower(): x for x in adapters or []}


def device_ids(adapt, dxgi_adapters, dxcore=None):
    """{luid: the generic id} of the GPUs and NPUs: the same ids as devices()"""
    gpus, npus = _ordered(adapt, dxgi_adapters, _by_luid(dxcore))
    return {**{a['luid'].lower(): f'gpu.{n}' for n, a in enumerate(gpus)}, **{l: f'npu.{n}' for n, l in enumerate(npus)}}


def devices(adapt, dxgi_adapters, dxcore=None):
    """the adapters with the generic id and the name: the GPUs from DXGI (all of them: the ids are the inventory's even without a
    counter; the software adapter is left out; integrated detection through DXCore), the NPUs from the neural engine (the name from DXCore).
    pci_slot in an adapter is its PCI address: it breaks the tie of two identical cards, as in the inventory"""
    from hw_ai_probe.inventory.windows import integrated
    core = _by_luid(dxcore); gpus, npus = _ordered(adapt, dxgi_adapters, core)
    def dedicated(a): return 0 if integrated(a, core) else (a.get('dedicated_mb') or 0)
    def row(dev, name, x, total):
        return {'device': dev, 'name': name, 'utilization_pct': x['utilization_pct'], 'memory_used_mb': x['memory_used_mb'],
                'shared_memory_used_mb': x['shared_memory_used_mb'], 'memory_mb': total, **NO_SENSORS, **NO_COMMIT}
    out = [{**row(f'gpu.{n}', a['name'], adapt.get(a['luid'].lower(), EMPTY), a.get('dedicated_mb') if dedicated(a) else None),
            **({'pci_slot': a['pci_slot']} if a.get('pci_slot') else {})} for n, a in enumerate(gpus)]
    return out + [row(f'npu.{n}', (core.get(l) or {}).get('name'), adapt[l], None) for n, l in enumerate(npus)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def memory_available_mb():
    """the RAM free now, in MB (MemAvailable on Linux, available physical memory on Windows, the free, inactive and speculative pages
    on macOS); None if unknown. It is not what a new program can take: see free_for_programs_mb"""
    return _memory().get('memory_available_mb')


def system_memory():
    """{'memory_mb', 'memory_available_mb', 'commit_limit_mb', 'commit_available_mb'} of the system now, in one reading, in MB. The
    commit is what the system promised to the programs, used or not: past its limit (RAM + page file) a program gets no more memory,
    whatever RAM is free. null where the system has no such limit (macOS, and Linux unless vm.overcommit_memory is 2) (ADR-0033)"""
    return _memory()


def commit_available_mb():
    """how much the system can still promise to programs now, in MB; None where it has no such limit (see system_memory)"""
    return _memory()['commit_available_mb']


def free_for_programs_mb(memory=None):
    """how much a new program can take now without going past the free RAM or the free commit, in MB: the smaller of the two that are
    known, None if none is. memory: a system_memory() already read"""
    memory = _memory() if memory is None else memory
    return min((v for v in (memory.get('memory_available_mb'), memory.get('commit_available_mb')) if v is not None), default=None)


def memory_from_vm_stat(total_bytes, vm_stat):
    """the system_memory() of a macOS, from the output of `sysctl -n hw.memsize` and of `vm_stat`. macOS has no
    single number for what a new program can take: it is the sum of the pages in VM_STAT_AVAILABLE. None for what was not read"""
    total = int(total_bytes) // MB if (total_bytes or '').strip().isdigit() else None
    page = re.search(r'page size of (\d+) bytes', vm_stat or '')
    pages = [int(m.group(1)) for name in VM_STAT_AVAILABLE for m in [re.search(rf'^{name}:\s+(\d+)\.?\s*$', vm_stat or '', re.M)] if m]
    return {'memory_mb': total or None, 'memory_available_mb': sum(pages) * int(page.group(1)) // MB if page and pages else None, **NO_COMMIT}


def memory_from_status(status):
    """the system_memory() of a Windows, from a filled MEMORYSTATUSEX: its 'page file' fields are the commit (RAM + page file)"""
    return {'memory_mb': round(status.ullTotalPhys / MB), 'memory_available_mb': round(status.ullAvailPhys / MB),
            'commit_limit_mb': round(status.ullTotalPageFile / MB), 'commit_available_mb': round(status.ullAvailPageFile / MB)}


def memory_from_meminfo(meminfo, overcommit):
    """the system_memory() of a Linux, from the text of /proc/meminfo and of /proc/sys/vm/overcommit_memory (None: not read)"""
    kb = {m.group(1): int(m.group(2)) for m in re.finditer(r'^(\w+):\s+(\d+)', meminfo or '', re.M)}
    out = {'memory_mb': kb.get('MemTotal', 0) // 1024 or None, 'memory_available_mb': kb.get('MemAvailable', 0) // 1024 or None, **NO_COMMIT}
    if (overcommit or '').strip() == STRICT_OVERCOMMIT and 'CommitLimit' in kb and 'Committed_AS' in kb:
        out.update(commit_limit_mb=kb['CommitLimit'] // 1024, commit_available_mb=max(0, kb['CommitLimit'] - kb['Committed_AS']) // 1024)
    return out


def _memory(system=None, run_cmd=None):
    """system_memory(), read from the system (Windows: GlobalMemoryStatusEx; Linux: /proc/meminfo; macOS: sysctl
    and vm_stat). system: platform.system(), to say which system this is; run_cmd: the function that runs a command on macOS"""
    if (system or platform.system()) == 'Darwin':                              # macOS has no /proc/meminfo
        run_cmd = run_cmd or common._default_run_cmd
        return memory_from_vm_stat(run_cmd(['sysctl', '-n', 'hw.memsize']), run_cmd(['vm_stat']))
    if os.name == 'nt':
        m = _MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): return memory_from_status(m)
        return dict(NO_MEMORY)
    return memory_from_meminfo(_read_from_system('proc/meminfo'), _read_from_system('proc/sys/vm/overcommit_memory'))


def _kernel_gpu_clock_mhz(read_sys, list_sys, slot):
    """the GPU clock now, as the kernel shows it to every user in the sysfs of the PCI device: a card's act_freq (drm/cardN), the
    first GT's act_freq (0 while the GPU sleeps), or the DPM level marked '*'; None when the driver shows none, or when the device is
    in runtime suspend (reading could wake it up)"""
    d = f'sys/bus/pci/devices/{slot}'
    if (read_sys(f'{d}/power/runtime_status') or '').strip() == 'suspended': return None
    cards = [c for c in list_sys(f'{d}/drm') if re.fullmatch(r'card\d+', c)]
    for rel in [f'{d}/drm/{c}/gt_act_freq_mhz' for c in cards] + [f'{d}/tile0/gt0/freq0/act_freq']:
        text = (read_sys(rel) or '').strip()
        if text.isdigit(): return int(text)
    level = next((l for l in (read_sys(f'{d}/pp_dpm_sclk') or '').splitlines() if l.rstrip().endswith('*')), '')
    m = re.search(r'(\d+)\s*mhz', level, re.I)
    return int(m.group(1)) if m else None


def _by_plugins(inventory, readings, read_sys=None, list_sys=None):
    """outside Windows, each GPU and NPU of the inventory with the usage its backend plugin read (matching backend and
    index); without a reading, the row shows unknown usage (null): the device exists, the number is what is missing"""
    read_sys, list_sys = read_sys or _read_from_system, list_sys or _list_from_system
    by = {(l['backend'], l['index']): l for l in readings}
    out = []
    for d in inventory.get('devices') or []:
        if d['type'] not in ('gpu', 'npu'): continue
        l = next((by[(b['name'], b.get('index'))] for b in d.get('backends') or [] if (b['name'], b.get('index')) in by), {})
        out.append({'device': d['id'], 'name': d['name'], 'utilization_pct': l.get('utilization_pct'), 'memory_used_mb': l.get('memory_used_mb'),
                    'shared_memory_used_mb': None, 'memory_mb': l.get('memory_mb'), 'temperature_c': l.get('temperature_c'), 'clock_mhz': l.get('clock_mhz'),
                    'pcie_generation': None, 'pcie_lane_count': None, **NO_COMMIT})
        slot = (d.get('raw') or {}).get('pci_slot')
        if slot:
            from hw_ai_probe.inventory import linux as _linux
            gen, lanes = _linux.pcie_link(read_sys, [f'sys/bus/pci/devices/{slot}'], 'current')
            out[-1].update(pcie_generation=gen, pcie_lane_count=lanes)
            if out[-1]['clock_mhz'] is None: out[-1]['clock_mhz'] = _kernel_gpu_clock_mhz(read_sys, list_sys, slot)   # no plugin: the kernel's
    return out


def _list_from_system(rel):
    """the names in a system folder by its path relative to the root (sys/...); [] if it does not exist"""
    try: return os.listdir(os.path.join(os.sep, *rel.split('/')))
    except OSError: return []


def _read_from_system(rel):
    """a system file by its path relative to the root (sys/..., proc/...); None if it does not exist"""
    try:
        with open(os.path.join(os.sep, *rel.split('/')), encoding='utf-8') as f: return f.read()
    except OSError: return None


def _with_link(rows, dxgi_adapters, links):
    """the current PCIe link of each Windows GPU, matching the DXGI vendor and model against the PnP id; two identical cards get
    none (there is no telling which is which: unknown rather than possibly wrong)"""
    for x in rows:
        a = next((a for a in dxgi_adapters if a.get('name') == x.get('name') and not a.get('software')), None)
        if not a or not a.get('vendor_id') or not a.get('device_id'): continue
        prefix = f"PCI\\VEN_{a['vendor_id']}&DEV_{a['device_id']}".upper()
        matches = [l for pnp, l in links.items() if pnp.startswith(prefix)]
        if len(matches) == 1: x.update(pcie_generation=matches[0].get('generation'), pcie_lane_count=matches[0].get('lane_count'))
    return rows


def _reading_of(x, rows, readings):
    """the reading of the card of a row: the one with its PCI address; without it, the one with its name (equal first, then
    matching), only when no other row nor reading has that name. None when there is no telling which card it is (ADR-0042)"""
    slot = x.get('pci_slot')
    if slot and sum(r.get('pci_slot') == slot for r in rows) == 1:
        same_slot = [l for l in readings if l.get('pci_slot') == slot]
        if len(same_slot) == 1: return same_slot[0]
    for same in (lambda a, b: a == b, common.names_match):
        named = [l for l in readings if l.get('name') and same(l['name'], x.get('name'))]
        if named: return named[0] if len(named) == 1 == sum(same(named[0]['name'], r.get('name')) for r in rows) else None
    return None


def _with_card_tool(rows, readings):
    """the temperature, the clock and the usage of each GPU from the plugin that reads the card (_reading_of). The usage is the higher
    of the plugin's and the counters': an NVIDIA card may show no CUDA engine in the counters, only the copies, and nvidia-smi says the load"""
    for x in rows:
        l = _reading_of(x, rows, readings)
        if not l: continue
        known = [v for v in (x['utilization_pct'], l.get('utilization_pct')) if v is not None]
        x.update(temperature_c=l.get('temperature_c'), clock_mhz=l.get('clock_mhz'), utilization_pct=max(known, default=None))
    return [{k: v for k, v in x.items() if k != 'pci_slot'} for x in rows]                 # the address only matches: it is not in the output


@functools.lru_cache(maxsize=1)
def _process_inventory():
    """outside Windows, get usage needs the inventory only for the ids; once per process (a monitor in a loop
    does not rerun the plugins on every reading; a card plugged in later shows up in the next process)"""
    from hw_ai_probe import inventory as _inventory
    return _inventory.collect()


def _awake(inventory, backend, read_sys):
    """True when a card of the inventory read by this backend is not in runtime suspend (asking its tool would wake it up)"""
    for d in inventory.get('devices') or []:
        if not any(b.get('name') == backend for b in d.get('backends') or []): continue
        slot = (d.get('raw') or {}).get('pci_slot')
        if not slot or (read_sys(f'sys/bus/pci/devices/{slot}/power/runtime_status') or '').strip() != 'suspended': return True
    return False


def temperatures(inventory=None, read_fn=None, system=None, cpu_temperature=None, readings=None, read_sys=None):
    """[{'device', 'temperature_c'}] of each device that has a sensor now (the RAM and the rows without a reading are left out), for
    whoever samples them while a job runs. Outside Windows only the sensors are read: the CPU one (hwmon) and the cards' plugins,
    each only when one of its cards is awake. On Windows the CPU reading comes from the performance counters, so it is the whole
    usage reading (about half a second). inventory: the one already collected (without it, it is collected once per process);
    a failure gives no reading"""
    system = system or platform.system()
    try:
        if read_fn or system == 'Windows':
            rows = (read_fn or read)(inventory=(lambda: inventory) if inventory is not None else None)   # read takes a function
        else:
            inv = inventory if inventory is not None else _process_inventory(); read_sys = read_sys or _read_from_system
            from hw_ai_probe import gpu_usage
            cards = (readings or gpu_usage.read_devices)(only=lambda backend: _awake(inv, backend, read_sys))
            rows = [{'device': 'cpu.0', 'temperature_c': (cpu_temperature or linux_cpu_temperature)()}]
            by = {(l['backend'], l.get('index')): l for l in cards}
            for d in inv.get('devices') or []:
                if d['type'] in ('gpu', 'npu'):
                    l = next((by[(b['name'], b.get('index'))] for b in d.get('backends') or [] if (b['name'], b.get('index')) in by), {})
                    rows.append({'device': d['id'], 'temperature_c': l.get('temperature_c')})
    except Exception: return []                                 # noqa: BLE001 — a sensor that fails never stops the job being watched
    return [{'device': r['device'], 'temperature_c': r['temperature_c']} for r in rows
            if r.get('device') != 'memory' and r.get('temperature_c') is not None]


def sample(inventory, device=None, read_sys=None):
    """read() with an inventory already collected, for whoever samples the usage while a job runs: a card that is asleep is not woken up,
    except the one the job is about to use (device: its id), whose memory before the job is the baseline"""
    from hw_ai_probe import gpu_usage
    read_sys = read_sys or _read_from_system
    used = {b['name'] for d in inventory.get('devices') or [] if d['id'] == device for b in d.get('backends') or []}
    only = lambda backend: backend in used or _awake(inventory, backend, read_sys)
    return read(inventory=lambda: inventory, readings=lambda: gpu_usage.read_devices(only=only))


def read(dxgi=None, system=None, dxcore=None, inventory=None, readings=None, counters=None, cpu=None, pcie=None, read_sys=None, warn=None):
    system = system or platform.system()
    from hw_ai_probe import gpu_usage
    m = _memory(); total, free = m.get('memory_mb'), m.get('memory_available_mb')
    used = total - free if total is not None and free is not None else None
    out = [{'device': 'memory', 'name': 'system memory', 'utilization_pct': round(used / total * 100, 1) if used is not None and total else None,
            'memory_used_mb': used, 'shared_memory_used_mb': None, 'memory_mb': total, **NO_SENSORS,
            **{k: m.get(k) for k in NO_COMMIT}}]
    device_readings = (readings or gpu_usage.read_devices)()
    if system != 'Windows':
        c = (cpu or (linux_cpu if system == 'Linux' else (lambda: {})))()
        inv = (inventory or _process_inventory)()
        name = next((d.get('name') for d in inv.get('devices') or [] if d['type'] == 'cpu'), None)
        return out + [_cpu_row(c, name)] + _by_plugins(inv, device_readings, read_sys)
    samples = (counters or pdh_counters)() or []
    if not samples and warn:                                     # without counters (sandbox, service turned off), usage comes out null
        warn({'source': 'pdh', 'problem': 'the performance counters gave no data: utilization of CPU, GPU and NPU is unknown (null)',
                'hint': 'run outside a sandbox, or check that the Performance Counters service is enabled (lodctr /r as administrator)'})
    try: dxgi_adapters = (dxgi or _dxgi.list_all)()
    except Exception: dxgi_adapters = []                     # noqa: BLE001
    try: core = (dxcore or _dxcore.list_all)()
    except Exception: core = []                                 # noqa: BLE001
    from hw_ai_probe.inventory import windows as _win
    try: links = (pcie or _win.pcie_links)() or {}
    except Exception: links = {}                                # noqa: BLE001 — without the link, the other numbers still hold
    rows = _with_link(devices(adapters(samples), dxgi_adapters, core), dxgi_adapters, links)
    return out + [_cpu_row(windows_cpu(samples), _windows_cpu_name())] + _with_card_tool(rows, device_readings)
