"""Windows: one PowerShell call with Get-CimInstance, JSON output; each section tolerates failure. Limits with no dependency:
the GPU memory comes from the registry (HardwareInformation.qwMemorySize; the CIM AdapterRAM caps at 4 GB and is ignored when it is at the ceiling);
AI accelerators (NPU) only show up if the driver registers them in the ComputeAccelerator/NeuralProcessor classes; for instructions, see instructions.py.
What is in those classes the system already says is an accelerator (identified, whatever the name: an NPU used to come out 'known: false');
the driver version comes from the registry and the model from the PCI ids, with no need for a backend."""
import ctypes, json, os, re

from hw_ai_probe.inventory import instructions
from hw_ai_probe.inventory.common import basic_cpu, names_match, new_device, pair, pci_slot

MB = 1048576
ADAPTER_RAM_CEILING = 4294967295                  # the field is 32-bit: at that value or above it does not give the real memory
INTEGRATED_MB = 512                             # a GPU with less dedicated memory than this (and shared memory) is integrated
GPU_CLASS = '{4d36e968-e325-11ce-bfc1-08002be10318}'
SCRIPT = (r"""[Console]::OutputEncoding=[Text.Encoding]::UTF8
$ErrorActionPreference='SilentlyContinue'
$r=[ordered]@{}
$r.gpu=@(Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,DriverVersion,AdapterRAM,PNPDeviceID)
$r.gpu_mem=@(Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\%s' | ForEach-Object { $p=Get-ItemProperty $_.PSPath; if ($p.DriverDesc) { [pscustomobject]@{name=$p.DriverDesc; mem=$p.'HardwareInformation.qwMemorySize'} } })
$r.accel=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='ComputeAccelerator' OR PNPClass='NeuralProcessor'" | Select-Object Name,Manufacturer,PNPClass,PNPDeviceID)
$r.mem_total=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$r.mem_modules=@(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType)
$r.disks=@(Get-CimInstance -Namespace root/Microsoft/Windows/Storage MSFT_PhysicalDisk | Select-Object FriendlyName,Size,MediaType,BusType)
$r.disks_win32=@(Get-CimInstance Win32_DiskDrive | Select-Object Model,Size,InterfaceType,MediaType)
$r.audio=@(Get-CimInstance Win32_SoundDevice | Select-Object Name,Manufacturer)
$r | ConvertTo-Json -Depth 4 -Compress""" % GPU_CLASS)
MEMORY_TYPES = {20: 'DDR', 21: 'DDR2', 24: 'DDR3', 26: 'DDR4', 27: 'LPDDR', 28: 'LPDDR2', 29: 'LPDDR3', 30: 'LPDDR4', 34: 'DDR5', 35: 'LPDDR5'}
BUSES = {1: 'scsi', 2: 'atapi', 3: 'ata', 7: 'usb', 8: 'raid', 10: 'sas', 11: 'sata', 12: 'sd', 13: 'mmc', 17: 'nvme'}
MEDIA = {3: 'hdd', 4: 'ssd'}


def _list(x):
    return [] if x is None else [x] if isinstance(x, dict) else list(x)


def _text(x): return (x or '').strip() or None


def _mb_from_bytes(v):
    if isinstance(v, list) and v and all(isinstance(b, int) for b in v): v = int.from_bytes(bytes(b % 256 for b in v), 'little')   # REG_BINARY
    if isinstance(v, bool) or not isinstance(v, (int, float)): return None
    return round(v / MB)


CPU_KEY = r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'


ENUM_KEY, CLASS_KEY = r'SYSTEM\CurrentControlSet\Enum', r'SYSTEM\CurrentControlSet\Control\Class'


def physical_cores():
    """the physical cores through the API (GetLogicalProcessorInformation: one RelationProcessorCore entry per core), or None"""
    info = _processor_info()
    return sum(1 for x in info if x.relation == 0) or None if info is not None else None


def cores_by_efficiency():
    """{efficiency class: cores} through GetLogicalProcessorInformationEx (RelationProcessorCore = 0; the EfficiencyClass
    byte of each record: the largest class is the performance one); None without the API"""
    try:
        k32 = ctypes.WinDLL('kernel32')
        f = k32.GetLogicalProcessorInformationEx
        f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]; f.restype = ctypes.c_int
        buffer_size = ctypes.c_ulong(0); f(0, None, ctypes.byref(buffer_size))
        if not buffer_size.value: return None
        buf = ctypes.create_string_buffer(buffer_size.value)
        if not f(0, buf, ctypes.byref(buffer_size)): return None
    except (AttributeError, OSError, ValueError): return None
    data, out, pos = buf.raw[:buffer_size.value], {}, 0
    while pos + 10 <= len(data):
        relation, size = int.from_bytes(data[pos:pos + 4], 'little'), int.from_bytes(data[pos + 4:pos + 8], 'little')
        if not size: break
        if relation == 0: out[data[pos + 9]] = out.get(data[pos + 9], 0) + 1   # Flags at +8, EfficiencyClass at +9
        pos += size
    return out or None


def largest_cache_mb():
    """the largest processor cache (usually the L3), in MB, through the same API (RelationCache = 2; Size is bytes 4 to 8 of the
    CACHE_DESCRIPTOR in the union), or None"""
    info = _processor_info()
    sizes = [int.from_bytes(bytes(x.union_data)[4:8], 'little') for x in info or [] if x.relation == 2]
    return round(max(sizes) / 2 ** 20, 1) if sizes and max(sizes) else None


class ProcessorInfo(ctypes.Structure):
    """SYSTEM_LOGICAL_PROCESSOR_INFORMATION. The union starts aligned to 8 (ULONGLONG Reserved[2]); with c_ubyte*16 it sat 4 bytes
    earlier and the cache size came out wrong (4 MB instead of 24)"""
    _fields_ = [('mask', ctypes.c_size_t), ('relation', ctypes.c_int), ('union_data', ctypes.c_ulonglong * 2)]


def _processor_info():
    """the entries of GetLogicalProcessorInformation, or None"""
    _Info = ProcessorInfo
    buffer_size = ctypes.c_ulong(0)
    try:
        k32 = ctypes.WinDLL('kernel32')                                       # the signature (32 and 64 bits)
        k32.GetLogicalProcessorInformation.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k32.GetLogicalProcessorInformation.restype = ctypes.c_int
        k32.GetLogicalProcessorInformation(None, ctypes.byref(buffer_size))
        buf = (_Info * (buffer_size.value // ctypes.sizeof(_Info)))()
        if not k32.GetLogicalProcessorInformation(buf, ctypes.byref(buffer_size)): return None
    except (AttributeError, OSError, ValueError): return None
    return list(buf)


def _hybrid(classes):
    """on a hybrid CPU (more than one efficiency class), the performance cores (the largest class) and the efficient ones (the rest)"""
    if not classes or len(classes) < 2: return {}
    largest = max(classes)
    return {'performance_core_count': classes[largest], 'efficient_core_count': sum(n for c, n in classes.items() if c != largest)}


def _cpu(ctx):
    """the CPU from the registry (the system says: identified), the cores from the API and the instructions from cpuid — the processor
    CIM took 1.3 s; without the registry (rare), the basics from the standard library, with the instructions"""
    instruction_set = (ctx.windows_instructions or instructions.from_windows)()
    name = ctx.registry(CPU_KEY, 'ProcessorNameString')
    if not name:
        basic = basic_cpu(ctx); basic.update(instructions=list(instruction_set), precisions=instructions.cpu_precisions(instruction_set))
        return basic
    return new_device('cpu', name=str(name).strip(), vendor=_text(ctx.registry(CPU_KEY, 'VendorIdentifier')),
                       model=_text(ctx.registry(CPU_KEY, 'Identifier')), instructions=list(instruction_set), precisions=instructions.cpu_precisions(instruction_set),
                       raw={'core_count': ctx.cores(), 'thread_count': os.cpu_count(), 'base_clock_mhz': ctx.registry(CPU_KEY, '~MHz'),
                            'cache_mb': ctx.cache_mb(), **_hybrid(ctx.core_classes())})


PCIE_KEY = '3ab22e31-8264-4b4e-9af5-a8d2d8e33e62'          # DEVPKEY_PciDevice_*: 9 to 12 = current and maximum link (speed, lanes)
DEVPROP_UINT32 = 7                                        # the type of the four link properties (checked before reading)
PCIE_PROPERTIES = (('generation', 9), ('lane_count', 10), ('max_generation', 11), ('max_lane_count', 12))


def pcie_links():
    """{uppercase PnP id: {generation, lane_count, max_generation, max_lane_count}} of each PCI device that has a PCIe link
    (the integrated GPU and the NPU inside the processor have none), through the device manager (cfgmgr32: works for any vendor)"""
    import ctypes, uuid
    from ctypes import wintypes
    try: cfg = ctypes.WinDLL('cfgmgr32')
    except (AttributeError, OSError): return {}
    class _Key(ctypes.Structure): _fields_ = [('fmtid', ctypes.c_byte * 16), ('pid', wintypes.ULONG)]
    U, PU = wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)                      # the signatures (32 and 64 bits)
    cfg.CM_Get_Device_ID_List_SizeW.argtypes = [PU, wintypes.LPCWSTR, U]
    cfg.CM_Get_Device_ID_ListW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_wchar), U, U]
    cfg.CM_Locate_DevNodeW.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.LPCWSTR, U]
    cfg.CM_Get_DevNode_PropertyW.argtypes = [wintypes.DWORD, ctypes.POINTER(_Key), PU, ctypes.c_void_p, PU, U]
    for f in (cfg.CM_Get_Device_ID_List_SizeW, cfg.CM_Get_Device_ID_ListW, cfg.CM_Locate_DevNodeW, cfg.CM_Get_DevNode_PropertyW): f.restype = U
    buffer_size = wintypes.ULONG()
    if cfg.CM_Get_Device_ID_List_SizeW(ctypes.byref(buffer_size), 'PCI', 1) != 0 or not buffer_size.value: return {}    # 1: CM_GETIDLIST_FILTER_ENUMERATOR
    buf = ctypes.create_unicode_buffer(buffer_size.value)
    if cfg.CM_Get_Device_ID_ListW('PCI', buf, buffer_size.value, 1) != 0: return {}
    out = {}
    for pnp in (x for x in buf[:buffer_size.value].split('\x00') if x):
        node = wintypes.DWORD()
        if cfg.CM_Locate_DevNodeW(ctypes.byref(node), pnp, 0) != 0: continue
        link = {}
        for prop, pid in PCIE_PROPERTIES:
            k = _Key(); ctypes.memmove(k.fmtid, uuid.UUID(PCIE_KEY).bytes_le, 16); k.pid = pid
            kind, value, t = wintypes.ULONG(), wintypes.ULONG(), wintypes.ULONG(ctypes.sizeof(wintypes.ULONG))
            if (cfg.CM_Get_DevNode_PropertyW(node, ctypes.byref(k), ctypes.byref(kind), ctypes.cast(ctypes.pointer(value), ctypes.c_void_p),
                                             ctypes.byref(t), 0) == 0 and kind.value == DEVPROP_UINT32):
                link[prop] = value.value or None
        if any(link.values()): out[pnp.upper()] = {prop: link.get(prop) for prop, _ in PCIE_PROPERTIES}
    return out


PCI_LOCATION = re.compile(r'PCI bus (\d+), device (\d+), function (\d+)|;\((\d+),(\d+),(\d+)\)\s*$', re.I)   # the text or the resource


def _pci_slot(ctx, pnp):
    """the PCI address (0000:bb:dd.f) from the registry LocationInformation; breaks ties between the ids of identical cards"""
    m = PCI_LOCATION.search(str(ctx.registry(f'{ENUM_KEY}\\{pnp}', 'LocationInformation') or '')) if pnp else None
    if not m: return None
    b, d, f = (int(x) for x in (m.groups()[:3] if m.group(1) else m.groups()[3:]))
    return pci_slot(b, d, f)


def _link_by_model(model, links):
    """when pnp_device_id is missing (DXGI fallback without CIM), match by PCI vendor:device if a single PCI device fits"""
    m = re.fullmatch(r'pci:([0-9a-f]{4}):([0-9a-f]{4})', str(model or ''), re.I)
    if not m: return {}
    prefix = f'PCI\\VEN_{m.group(1)}&DEV_{m.group(2)}'.upper()
    matches = [l for pnp, l in links.items() if pnp.startswith(prefix)]
    return matches[0] if len(matches) == 1 else {}


def _with_link(d, links):
    l = links.get(str(d['raw'].get('pnp_device_id') or '').upper()) or _link_by_model(d.get('model'), links)
    d.update(max_pcie_generation=l.get('max_generation'), max_pcie_lane_count=l.get('max_lane_count'))


def _driver(ctx, pnp):
    """the version and vendor of a device driver from the registry (Enum\\<id>\\Driver → Class\\<driver>); the CIM list of
    signed drivers took 2.7 s"""
    key = ctx.registry(f'{ENUM_KEY}\\{pnp}', 'Driver') if pnp else None
    if not key: return {}
    return {'version': _text(ctx.registry(f'{CLASS_KEY}\\{key}', 'DriverVersion')),
            'vendor': _text(ctx.registry(f'{CLASS_KEY}\\{key}', 'ProviderName'))}


def _gpu_memories(data):
    return [(_text(m.get('name')), m.get('mem')) for m in _list((data or {}).get('gpu_mem'))]


def _gpu_memory(name, memories):
    return next((_mb_from_bytes(m) for n, m in memories if n and name and (n.lower() == name.lower() or names_match(n, name)) and _mb_from_bytes(m)), None)


def _gpus(data):
    memories = _gpu_memories(data)
    out = []
    for g in _list(data.get('gpu')):
        name = _text(g.get('Name'))
        mem = _gpu_memory(name, memories)
        ram = g.get('AdapterRAM')
        if mem is None and isinstance(ram, int) and 0 < ram < ADAPTER_RAM_CEILING: mem = _mb_from_bytes(ram)
        out.append(new_device('gpu', name=name, vendor=_text(g.get('AdapterCompatibility')), driver_version=_text(g.get('DriverVersion')),
                               memory_mb=mem, model=_pci_model(g.get('PNPDeviceID')),
                               raw={'pnp_device_id': g.get('PNPDeviceID')}))
    return out


def _pci_model(pnp):
    ids = re.search(r'VEN_([0-9A-Fa-f]{4})&DEV_([0-9A-Fa-f]{4})', pnp or '')
    return f'pci:{ids.group(1).lower()}:{ids.group(2).lower()}' if ids else None


def integrated(dxgi_adapter, by_luid):
    """the system signal (DXCore: IsIntegrated); without it, the rule: little dedicated memory and some shared memory"""
    signal = (by_luid.get((dxgi_adapter.get('luid') or '').lower()) or {}).get('integrated')
    if signal is not None: return signal
    return (dxgi_adapter.get('dedicated_mb') or 0) < INTEGRATED_MB and (dxgi_adapter.get('shared_mb') or 0) > 0


def _dxgi_model(a): return f'pci:{a["vendor_id"]}:{a["device_id"]}' if a.get('vendor_id') and a.get('device_id') else None


def _with_dxgi(gpus, adapters, dxcore=()):
    """DXGI gives the dedicated and shared memory of each GPU and its order (the DirectML one: raw.dxgi_index); DXCore says
    whether it is integrated (an integrated one comes out shared even without a plugin). One adapter per GPU, matched by PCI address,
    PCI ids or name (common.pair); two identical cards without the address get no dxgi_index (ADR-0043)"""
    by_luid = {(x.get('luid') or '').lower(): x for x in dxcore or []}
    real = [x for x in adapters if not x.get('software')]
    for a, (at, certain) in zip(real, pair([{**x, 'model': _dxgi_model(x)} for x in real], gpus)):
        if at is None: continue
        g = gpus[at]
        if certain: g['raw']['dxgi_index'] = a['index']
        if integrated(a, by_luid): g['shared_memory'] = True
        elif g['memory_mb'] is None and a.get('dedicated_mb'): g['memory_mb'] = a['dedicated_mb']
    return gpus


def _gpus_from_dxgi(adapters, data=None):
    """without CIM, the GPUs come from DXGI (name, PCI ids) and registry gpu_mem when present; software (Basic Render) is left out"""
    memories = _gpu_memories(data)
    out = []
    for a in adapters:
        if a.get('software'): continue
        name = _text(a.get('name'))
        out.append(new_device('gpu', name=name, model=_dxgi_model(a),
                              memory_mb=_gpu_memory(name, memories), raw={'source': 'dxgi', **({'pci_slot': a['pci_slot']} if a.get('pci_slot') else {})}))
    return out


def _dxcore_shared(x):
    """true when DXCore flags the adapter as integrated, or when it has shared memory without dedicated memory"""
    if x.get('integrated') is not None: return bool(x['integrated'])
    return (x.get('dedicated_mb') or 0) < INTEGRATED_MB and (x.get('shared_mb') or 0) > 0


def _shared_by_dxcore(d, dxcore):
    """True when the DXCore adapter of this device (the same PCI model, or a matching name) says it runs on the system RAM"""
    def same(x):
        model = f'pci:{x["vendor_id"]}:{x["device_id"]}' if x.get('vendor_id') and x.get('device_id') else None
        return (model and model == d.get('model')) or names_match(x.get('name'), d.get('name'))
    return any(x.get('hardware') and _dxcore_shared(x) and same(x) for x in dxcore)


def _dxcore_npus(dxcore, adapters, already):
    """a hardware adapter that DXCore lists (ML) and DXGI does not (DXGI only lists video cards) is an accelerator; it comes in
    as an NPU if nobody else listed it (the CIM name and the DXCore name may differ: 'Fake(R) AI Boost' × 'Fake AI Boost').
    CIM may give a generic name ('NPU Compute Accelerator Device') that matches none; each CIM accelerator with no name match
    gets an unpaired DXCore adapter, in order (they are the same card seen by two sources)"""
    graphics = {(a.get('luid') or '').lower() for a in adapters}
    loose = [x for x in dxcore if x.get('hardware') and (x.get('luid') or '').lower() not in graphics
              and not any(names_match(x.get('name'), d.get('name')) for d in already)]
    unpaired = [d for d in already if d['type'] == 'npu' and not any(names_match(x.get('name'), d.get('name')) for x in dxcore)]
    return [new_device('npu', name=_text(x.get('name')),
                       model=f'pci:{x["vendor_id"]}:{x["device_id"]}' if x.get('vendor_id') and x.get('device_id') else None,
                       shared_memory=_dxcore_shared(x), raw={'luid': x.get('luid'), 'source': 'dxcore'}) for x in loose[len(unpaired):]]


def _accelerators(ctx, data):
    out = []
    for a in _list(data.get('accel')):
        name, pnp = _text(a.get('Name')), a.get('PNPDeviceID') or ''
        drv = _driver(ctx, pnp)
        out.append(new_device('npu', name=name, vendor=_text(a.get('Manufacturer')) or drv.get('vendor'),
                               driver_version=drv.get('version'), model=_pci_model(pnp),
                               raw={'name': a.get('Name'), 'manufacturer': a.get('Manufacturer'), 'pnp_class': a.get('PNPClass'),
                                    'pnp_device_id': a.get('PNPDeviceID')}))
    return out


def _memory(data):
    mods = [{'memory_mb': _mb_from_bytes(m.get('Capacity')), 'speed_mhz': m.get('Speed') or m.get('ConfiguredClockSpeed'),
             'type': MEMORY_TYPES.get(m.get('SMBIOSMemoryType'), 'unknown')} for m in _list(data.get('mem_modules'))]
    total = _mb_from_bytes(data.get('mem_total'))
    if total is None and mods and all(m['memory_mb'] for m in mods): total = sum(m['memory_mb'] for m in mods)
    return {'memory_mb': total, 'modules': mods}


def _gb(v): return round(v / 1e9, 1) if isinstance(v, (int, float)) else None


def _disks(data):
    out = [{'model': _text(d.get('FriendlyName')), 'size_gb': _gb(d.get('Size')), 'type': MEDIA.get(d.get('MediaType'), 'unknown'),
            'bus': BUSES.get(d.get('BusType'), 'unknown')} for d in _list(data.get('disks'))]
    if out: return out
    return [{'model': _text(d.get('Model')), 'size_gb': _gb(d.get('Size')), 'type': 'unknown',
             'bus': (_text(d.get('InterfaceType')) or 'unknown').lower()} for d in _list(data.get('disks_win32'))]


CIM_HINT = ('the system query (PowerShell Get-CimInstance / WMI) gave no data: run outside a sandbox or with access to WMI; '
            'devices, memory and disks may be missing')
CIM_SECTIONS = (('disks', ('disks', 'disks_win32'), 'no disk listed'),)
CIM_KEYS = ('gpu', 'accel', 'mem_total', 'mem_modules', 'disks', 'disks_win32', 'audio')   # excludes gpu_mem (registry)


DXGI_HINT = 'GPU memory and the DirectML order may be missing'


def _warn_cim(ctx, data, adapters):
    """a CIM that does not answer (or answers without a section every machine has) becomes a warning, instead of degrading silently.
    What another source covers does not warn (the GPUs through DXGI; the memory size through the direct API, which _check verifies at the end)"""
    if not data or not any(data.get(k) for k in CIM_KEYS):
        ctx.warn('cim', 'PowerShell Get-CimInstance gave no answer', CIM_HINT); return
    for name, keys, issue in CIM_SECTIONS:
        if not any(_list(data.get(k)) for k in keys): ctx.warn(f'cim.{name}', issue, CIM_HINT)
    if not _list(data.get('gpu')) and not any(not a.get('software') for a in adapters):
        ctx.warn('cim.gpu', 'no video adapter listed (DXGI lists none either)', CIM_HINT)


def collect(ctx):
    output = ctx.run_cmd(['powershell', '-NoProfile', '-Command', SCRIPT], 120)
    try: data = json.loads(output) if output else {}
    except ValueError: data = {}
    if not isinstance(data, dict): data = {}
    try:
        adapters = ctx.dxgi() or []
        if not adapters: ctx.warn('dxgi', 'DXGI listed no adapter (every Windows lists at least the software one)', DXGI_HINT)
    except Exception as e:                                              # noqa: BLE001 — without DXGI, the GPU stays as the system said
        adapters = []; ctx.warn('dxgi', f'DXGI failed: {e}'[:200], DXGI_HINT)
    _warn_cim(ctx, data, adapters)
    try: dxcore = getattr(ctx, 'dxcore', lambda: [])() or []
    except Exception as e:                                              # noqa: BLE001
        dxcore = []; ctx.warn('dxcore', f'DXCore failed: {e}'[:200], 'integrated GPUs and NPUs may be missing or misread')
    gpus = _gpus(data) or _gpus_from_dxgi(adapters, data)
    for g in gpus:
        slot = _pci_slot(ctx, g['raw'].get('pnp_device_id'))
        if slot: g['raw']['pci_slot'] = slot
    gpus = _with_dxgi(gpus, adapters, dxcore)
    try: links = getattr(ctx, 'pcie', lambda: {})() or {}
    except Exception as e:                                              # noqa: BLE001
        links = {}; ctx.warn('pcie', f'PCIe link query failed: {e}'[:200], 'the PCIe generation and lanes stay unknown')
    for g in gpus: _with_link(g, links)
    accel = _accelerators(ctx, data)
    for a in accel:
        if _shared_by_dxcore(a, dxcore): a['shared_memory'] = True        # an NPU on the system RAM, as DXCore reports it
    accel += _dxcore_npus(dxcore, adapters, gpus + accel)
    for a in accel:
        slot = _pci_slot(ctx, a['raw'].get('pnp_device_id'))
        if slot: a['raw']['pci_slot'] = slot
        _with_link(a, links)
    return {'devices': [_cpu(ctx)] + gpus + accel, 'memory': _memory(data), 'disks': _disks(data),
            'audio': [{'name': _text(a.get('Name')), 'vendor': _text(a.get('Manufacturer'))} for a in _list(data.get('audio'))]}
