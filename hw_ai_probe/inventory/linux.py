"""Linux: /proc/cpuinfo (the flags are the instructions), /proc/meminfo, /sys/class/drm, /sys/class/accel, /sys/block,
/proc/asound/cards and, if present, lspci (names and vendors; accelerators and audio without a driver) and lscpu (the name of a CPU that
/proc/cpuinfo does not name, as on 64-bit ARM). The memory modules come from the DMI table
that systemd's udev reads and leaves readable by everyone (no root, no dmidecode); without udev, 'modules' stays empty; without lspci, GPU/NPU
come in with the PCI ids in place of the name.
Paths are read starting from ctx.root, so tests can use a fake tree."""
import os, re

from hw_ai_probe.inventory import instructions
from hw_ai_probe.inventory.common import basic_cpu, new_device

MB = 1048576
BYTES_PER_SECTOR = 512
IGNORED_IN_BLOCK = ('loop', 'ram', 'zram', 'dm-', 'md', 'sr', 'fd', 'nbd')
GPU_CLASS, ACCELERATOR_CLASS, AUDIO_CLASS = '03', '12', '04'          # the start of the PCI class code


def _key_value(text, sep=':'):
    d = {}
    for row in text.splitlines():
        if sep in row:
            k, v = row.split(sep, 1); d.setdefault(k.strip(), v.strip())
    return d


def _first_cpu(txt):
    """(the key/values of the first processor in /proc/cpuinfo, its flags)"""
    blocks = [b for b in re.split(r'\n\s*\n', txt or '') if b.strip()]
    d = _key_value(blocks[0]) if blocks else {}
    return d, (d.get('flags') or d.get('Features') or '').split()


def in_virtual_machine(flags):
    """the CPU flags say the system runs under a hypervisor (a VM): its clock and its PCI topology are the host's choice"""
    return 'hypervisor' in flags


LSCPU = ['env', 'LC_ALL=C', 'lscpu']                                 # its labels are translated in other languages


def _name_from_lscpu(ctx):
    """the CPU name lscpu knows, one for each kind of core ('Cortex-A55 + Cortex-A76'); None without lscpu or when it does not know ('-')"""
    text = (ctx.run_cmd(LSCPU) or '') if ctx.find('lscpu') else ''
    names = re.findall(r'^\s*Model name:[ \t]*(\S.*?)\s*$', text, re.M)
    return ' + '.join(dict.fromkeys(n for n in names if n != '-')) or None


def _name_from_ids(txt):
    """'ARM 0x41:0xd05 + 0x41:0xd0b': the implementer and part numbers of each kind of core (only ARM has them); None without them"""
    ids = re.findall(r'^CPU implementer\s*:\s*(\S+)(?:\n.+)*?\nCPU part\s*:\s*(\S+)', txt, re.M)
    return 'ARM ' + ' + '.join(dict.fromkeys(f'{i}:{p}' for i, p in ids)) if ids else None


def _cpu_name(ctx, txt, d):
    """the name /proc/cpuinfo gives (d: its first processor); where it gives none, as on 64-bit ARM, lscpu's, else the ids"""
    return d.get('model name') or _name_from_lscpu(ctx) or d.get('Hardware') or d.get('Processor') or _name_from_ids(txt)


def _cpu(ctx):
    txt = ctx.read('proc/cpuinfo')
    if not txt: return basic_cpu(ctx)
    d, flags = _first_cpu(txt)
    threads = len(re.findall(r'^processor\s*:', txt, re.M)) or None
    instruction_set = instructions.from_flags(flags)
    model = f"Family {d['cpu family']} Model {d.get('model', '?')} Stepping {d.get('stepping', '?')}" if 'cpu family' in d else None
    return new_device('cpu', name=_cpu_name(ctx, txt, d), vendor=d.get('vendor_id') or d.get('CPU implementer'),
                       model=model, instructions=instruction_set, precisions=instructions.cpu_precisions(instruction_set),
                       raw={'core_count': int(d['cpu cores']) if d.get('cpu cores', '').isdigit() else None, 'thread_count': threads,
                            'base_clock_mhz': _base_clock(ctx, d, flags), 'cache_mb': largest_cache_mb(ctx.read, ctx.list_all), **_hybrid(ctx)})


def _range(text):
    """'0-11,16' → {0, …, 11, 16} (the CPU lists of /sys)"""
    out = set()
    for part in (text or '').strip().split(','):
        if '-' in part: a, b = part.split('-'); out |= set(range(int(a), int(b) + 1))
        elif part.strip().isdigit(): out.add(int(part))
    return out


def _hybrid(ctx):
    """on a hybrid CPU, the performance cores (/sys/devices/cpu_core/cpus) and the efficient ones (cpu_atom and, when present,
    cpu_lowpower), counting physical cores by the siblings of each CPU (topology/thread_siblings_list); {} on any other CPU"""
    def cores(items):
        return len({(ctx.read(f'sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list') or str(c)).strip() for c in items})
    p = _range(ctx.read('sys/devices/cpu_core/cpus'))
    e = _range(ctx.read('sys/devices/cpu_atom/cpus')) | _range(ctx.read('sys/devices/cpu_lowpower/cpus'))
    return {'performance_core_count': cores(p), 'efficient_core_count': cores(e)} if p and e else {}


def largest_cache_mb(read, list_all):
    """the largest processor cache (usually the L3) from /sys (cpu0/cache/index*/size: '24576K', '32M'), in MB, or None"""
    base = 'sys/devices/system/cpu/cpu0/cache'; sizes = []
    for d in list_all(base) or []:
        m = re.fullmatch(r'\s*(\d+)\s*([KMG]?)\s*', read(f'{base}/{d}/size') or '')
        if m: sizes.append(int(m.group(1)) * {'': 1 / 2 ** 20, 'K': 1 / 1024, 'M': 1, 'G': 1024}[m.group(2)])
    return round(max(sizes), 1) if sizes else None


CLOCK_IN_NAME = re.compile(r'@\s*(\d+(?:\.\d+)?)\s*GHz', re.I)   # 'Processor @ 2.30GHz': the nominal clock the name declares


def _base_clock(ctx, cpuinfo, flags):
    """the CPU base clock in MHz: cpufreq base_frequency (intel_pstate, in kHz); else the '@ N GHz' of the name; else, inside a
    hypervisor (a VM has no base_frequency), half the 'bogomips' of cpuinfo: the kernel computes it at boot as twice the clock of the
    time counter (TSC), which runs at the nominal clock. 'cpu MHz' is the clock of the moment, in a VM too when the host exposes
    aperfmperf (2617 to 3370 MHz within 6 s on a 2445 MHz CPU), and the maximum is the turbo: neither will do. None without any"""
    v = (ctx.read('sys/devices/system/cpu/cpu0/cpufreq/base_frequency') or '').strip()
    if v.isdigit(): return int(v) // 1000
    m = CLOCK_IN_NAME.search(cpuinfo.get('model name') or '')
    if m: return round(float(m.group(1)) * 1000)
    try: return round(float(cpuinfo['bogomips']) / 2) or None if in_virtual_machine(flags) else None
    except (KeyError, ValueError): return None


UDEV_DMI = 'run/udev/data/+dmi:id'                                   # the udev database entry of /sys/class/dmi/id
UDEVADM_DMI = ['udevadm', 'info', '--query=property', '--path=/devices/virtual/dmi/id']


def _dmi_properties(ctx):
    """the udev properties of the DMI table: its database file ('E:KEY=VALUE'); without it, udevadm ('KEY=VALUE'); else {}"""
    text = ctx.read(UDEV_DMI)
    if text: return _key_value('\n'.join(r[2:] for r in text.splitlines() if r.startswith('E:')), '=')
    return _key_value(ctx.run_cmd(UDEVADM_DMI) or '', '=') if ctx.find('udevadm') else {}


def _modules(ctx):
    """the installed memory modules (MEMORY_DEVICE_<n>_*, from systemd's dmi_memory_id); an empty slot (PRESENT=0, no size) is left out"""
    props, out = _dmi_properties(ctx), []
    for n in sorted({int(k.split('_')[2]) for k in props if re.match(r'MEMORY_DEVICE_\d+_', k)}):
        get = lambda field: props.get(f'MEMORY_DEVICE_{n}_{field}')
        size, speed = get('SIZE'), get('SPEED_MTS') or get('CONFIGURED_SPEED_MTS')
        if get('PRESENT') == '0' or not (size or '').isdigit() or not int(size): continue
        out.append({'memory_mb': int(size) // MB, 'speed_mhz': int(speed) if (speed or '').isdigit() else None,
                    'type': get('TYPE') or 'unknown'})
    return out


def _memory(ctx):
    m = re.search(r'^MemTotal:\s+(\d+)\s*kB', ctx.read('proc/meminfo') or '', re.M)
    return {'memory_mb': int(m.group(1)) // 1024 if m else None, 'modules': _modules(ctx)}


# ---------------- lspci -mm -D -nn ----------------
def _lspci(ctx):
    """{slot: {class, class_code, vendor, name}}; empty if there is no lspci"""
    if not ctx.find('lspci'): return {}
    output = ctx.run_cmd(['lspci', '-mm', '-D', '-nn']) or ''
    out = {}
    for row in output.splitlines():
        fields = re.findall(r'"([^"]*)"', row)
        if len(fields) < 3 or not row.split(): continue
        code = re.search(r'\[([0-9a-f]{4})\]\s*$', fields[0])
        def clean(t):
            t = re.sub(r'\s*\[[0-9a-f]{4}\]\s*$', '', t); m = re.match(r'^.*?\[(.+)\]$', t)
            return m.group(1) if m else t
        out[row.split()[0]] = {'class': fields[0], 'class_code': code.group(1) if code else '', 'vendor': clean(fields[1]), 'name': clean(fields[2])}
    return out


def _hex(ctx, rel):
    t = (ctx.read(rel) or '').strip().lower()
    return t[2:] if t.startswith('0x') else t or None


def _pci_sysfs(ctx, device_dir):
    uevent = _key_value(ctx.read(device_dir + '/uevent') or '', '=')
    return {'vid': _hex(ctx, device_dir + '/vendor'), 'did': _hex(ctx, device_dir + '/device'), 'driver': uevent.get('DRIVER'),
            'slot': uevent.get('PCI_SLOT_NAME'), 'class': _hex(ctx, device_dir + '/class')}


ROOT_BUS = re.compile(r'pci[0-9a-f]{4}:[0-9a-f]{2}')   # the sysfs folder of a PCI root bus (pci0000:00): its children have no bridge above
# (a 5-digit domain such as pci10000:e0 is a VMD domain, behind a VMD endpoint: left out on purpose)


def on_root_bus(ctx, device_dir, vm=False):
    """True when the device hangs straight off a PCI root bus, with no bridge or port above it: part of the processor or chipset
    (ADR-0022). Unknown topology (no sysfs link) or a virtual machine, whose virtual bus holds passed-through cards: False"""
    real = ctx.resolve(device_dir) if device_dir and not vm else None
    parts = real.split('/') if real else []
    return len(parts) >= 2 and bool(ROOT_BUS.fullmatch(parts[-2]))


def _by_pci(ctx, dirs, kind, pci_class, lspci, vm=False):
    """devices of one type coming from sysfs, enriched (and completed) by lspci; key = PCI address"""
    findings = {}
    for n, rel in enumerate(dirs):
        p = _pci_sysfs(ctx, rel)
        if kind == 'gpu' and p['class'] and not p['class'].startswith(GPU_CLASS): continue
        vram = (ctx.read(rel + '/mem_info_vram_total') or '').strip()
        findings[p['slot'] or f'sys{n}'] = (p, int(vram) // MB if vram.isdigit() else None, rel)
    for slot, l in lspci.items():
        if l['class_code'][:2] == pci_class and slot not in findings: findings[slot] = (None, None, None)
    out = []
    for slot, (p, mem, rel) in findings.items():
        l = lspci.get(slot)
        vid, did = (p or {}).get('vid'), (p or {}).get('did')
        name = l['name'] if l else (f'PCI {vid}:{did}' if vid else None)
        raw = {'driver': (p or {}).get('driver'), 'pci_slot': slot if not slot.startswith('sys') else None, 'pci_class': l['class'] if l else None}
        drv = (p or {}).get('driver')                                 # the driver module version, when the module says
        version = ((ctx.read(f'sys/module/{drv}/version') or '').strip() or None) if drv else None
        dirs_link = [d for d in (rel, None if slot.startswith('sys') else f'sys/bus/pci/devices/{slot}') if d]
        gen, lanes = pcie_link(ctx.read, dirs_link, 'max')                         # the maximum PCIe link
        out.append(new_device(kind, name=name, vendor=l['vendor'] if l else None, memory_mb=mem, driver_version=version,
                               model=f'pci:{vid}:{did}' if vid and did else None, raw=raw,   # the PCI/sysfs class already says what it is: identified
                               max_pcie_generation=gen, max_pcie_lane_count=lanes,
                               shared_memory=kind == 'gpu' and mem is None and on_root_bus(ctx, rel, vm)))
    return out


def render_node(ctx, d):
    """the DRM render node of a card of the inventory (/dev/dri/renderD129), by its PCI address; None when the system gives none"""
    slot = (d.get('raw') or {}).get('pci_slot')
    nodes = [n for n in ctx.list_all(f'sys/bus/pci/devices/{slot}/drm') if re.fullmatch(r'renderD\d+', n)] if slot else []
    return f'/dev/dri/{nodes[0]}' if nodes else None


PCIE_LANE_COUNTS = (1, 2, 4, 8, 12, 16, 32)    # the widths a PCIe link can have; sysfs says 255 when there is no link


PCIE_GENERATIONS = {'2.5': 1, '5.0': 2, '5': 2, '8.0': 3, '8': 3, '16.0': 4, '16': 4, '32.0': 5, '32': 5, '64.0': 6, '64': 6}


def pcie_gen(text):
    """'16.0 GT/s PCIe' → 4 (the generation from the link speed); unknown → None"""
    m = re.match(r'\s*([\d.]+)\s*GT/s', text or '')
    return PCIE_GENERATIONS.get(m.group(1)) if m else None


def pcie_link(read, dirs, which):
    """(generation, lanes) of the 'max' or 'current' link of a PCI device, in the first sysfs directory that says"""
    for d in dirs:
        gen = pcie_gen(read(f'{d}/{which}_link_speed'))
        lanes = (read(f'{d}/{which}_link_width') or '').strip()
        lanes = int(lanes) if lanes.isdigit() and int(lanes) in PCIE_LANE_COUNTS else None
        if gen or lanes: return gen, lanes
    return None, None


def _gpus(ctx, lspci):
    dirs = [f'sys/class/drm/{c}/device' for c in ctx.list_all('sys/class/drm') if re.fullmatch(r'card\d+', c)]
    vm = in_virtual_machine(_first_cpu(ctx.read('proc/cpuinfo'))[1])
    return _by_pci(ctx, dirs, 'gpu', GPU_CLASS, lspci, vm)


def _accelerators(ctx, lspci):
    dirs = [f'sys/class/accel/{c}/device' for c in ctx.list_all('sys/class/accel') if re.fullmatch(r'accel\d+', c)]
    return _by_pci(ctx, dirs, 'npu', ACCELERATOR_CLASS, lspci)


def _audio(ctx, lspci):
    cards = []
    for row in (ctx.read('proc/asound/cards') or '').splitlines():
        m = re.match(r'^\s*\d+\s+\[[^\]]*\]:\s*(.+?)\s+-\s+(.+?)\s*$', row)
        if m: cards.append({'name': m.group(2), 'vendor': None})
    if cards: return cards
    return [{'name': l['name'], 'vendor': l['vendor']} for l in lspci.values() if l['class_code'][:2] == AUDIO_CLASS]


def _bus(ctx, name):
    if name.startswith('nvme'): return 'nvme'
    if name.startswith('mmcblk'): return 'mmc'
    try: rel = os.path.relpath(os.path.realpath(ctx.filepath('sys/block/' + name)), os.path.realpath(ctx.root)).replace('\\', '/')
    except ValueError: return 'unknown'
    return 'usb' if '/usb' in rel else 'sata' if '/ata' in rel else 'virtio' if 'virtio' in rel else 'unknown'


def _disks(ctx):
    out = []
    for name in ctx.list_all('sys/block'):
        if name.startswith(IGNORED_IN_BLOCK): continue
        sectors = (ctx.read(f'sys/block/{name}/size') or '').strip()
        rot = (ctx.read(f'sys/block/{name}/queue/rotational') or '').strip()
        out.append({'model': (ctx.read(f'sys/block/{name}/device/model') or '').strip() or name,
                    'size_gb': round(int(sectors) * BYTES_PER_SECTOR / 1e9, 1) if sectors.isdigit() else None,
                    'type': {'0': 'ssd', '1': 'hdd'}.get(rot, 'unknown'), 'bus': _bus(ctx, name)})
    return out


def collect(ctx):
    lspci = _lspci(ctx)
    return {'devices': [_cpu(ctx)] + _gpus(ctx, lspci) + _accelerators(ctx, lspci), 'memory': _memory(ctx), 'disks': _disks(ctx), 'audio': _audio(ctx, lspci)}
