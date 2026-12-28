"""Common pieces of the inventory: the context (how to run commands, import modules, find tools and read files, all
replaceable in tests), the format of a device, matching what a plugin found with what the system listed, numbering the ids and removing
personal data. Standard library only. There are no vendors here: the type comes from the device class or from generic words."""
import glob, json, os, platform, re, shutil, subprocess, sys, threading

TYPE_ORDER = ('cpu', 'gpu', 'npu')           # the list comes out in this order; the rest (unknown…) comes after
DEFAULT_TIMEOUT_S = 60
_NPU_NAME = re.compile(r'\b(npu|vpu|tpu|neural|inference)\b', re.I)
_WINDOWS_TOOLS_FOLDER = ('System32',)


# one runtime import at a time in this process: the collectors run in threads and several runtimes load NumPy, each by another of its
# modules. Two at once and Python, to avoid a deadlock, hands one of them NumPy half loaded: both imports fail, and NumPy, a C
# extension, cannot be loaded again in the process. The import system is one per process, so this lock is too
IMPORT_LOCK = threading.Lock()


def quiet_env():
    """the variables that turn off the runtimes' own telemetry: each plugin's QUIET_ENV (ADR-0023). Read on every call, not
    cached: a plugin that failed to load once must not leave its runtime with telemetry for the rest of the process"""
    from hw_ai_probe.inventory import backends
    env = {}
    for _, m in backends.discover(): env.update(getattr(m, 'QUIET_ENV', None) or {})
    return env


def _default_run_cmd(cmd, timeout=DEFAULT_TIMEOUT_S):
    """the output of the command, or None if it does not exist, failed or took too long. It runs with the runtimes' telemetry off
    (quiet_env), unless the environment already sets those variables"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout,
                           env={**quiet_env(), **os.environ})
    except (OSError, subprocess.SubprocessError): return None
    return r.stdout if r.returncode == 0 else None


def _default_import(name):
    """the module, or None. The runtimes read their telemetry variable when imported: it is set first (unless already set). One import
    at a time (IMPORT_LOCK)"""
    import importlib
    for k, v in quiet_env().items(): os.environ.setdefault(k, v)
    try:
        with IMPORT_LOCK: return importlib.import_module(name)
    except Exception: return None                                  # noqa: BLE001 — missing or broken module: the plugin disappears


def _default_find(name):
    found = shutil.which(name)
    if found or platform.system() != 'Windows': return found
    for folder in _WINDOWS_TOOLS_FOLDER:                       # driver tools are often outside PATH
        p = os.path.join(os.environ.get('SystemRoot', 'C:\\Windows'), folder, name + '.exe')
        if os.path.exists(p): return p
    return None


# a backend module may live in another Python (OpenVINO in an environment of its own). Which one: HW_AI_PROBE_PYTHON_<BACKEND>;
# then the library configuration file (backend_python); then the search in the python_search folders (each environment tested once)
PROBE = ('import importlib.util, json, sys; print(json.dumps({m: importlib.util.find_spec(m) is not None for m in sys.argv[1:]}))')
PYTHON_EXECUTABLES = ('Scripts/python.exe', 'bin/python')
PROBE_TIMEOUT_S = 30


def python_has_module(python, module):
    """True when that Python finds the module (the same probe as the search, run with -I); False when it does not or cannot run"""
    try: found = json.loads((_default_run_cmd([python, '-I', '-c', PROBE, module], PROBE_TIMEOUT_S) or '').strip().splitlines()[-1])
    except (ValueError, IndexError): return False
    return bool(isinstance(found, dict) and found.get(module))


def probed_modules():
    """the Python modules the backend plugins use (the MODULE constant of each one): all in a single probe"""
    from hw_ai_probe.inventory import backends
    return [m.MODULE for _, m in backends.discover() if getattr(m, 'MODULE', None)]


def config_path():
    return os.environ.get('HW_AI_PROBE_CONFIG') or os.path.join(os.path.expanduser('~'), '.hw-ai-probe', 'config.json')


def read_config():
    try:
        with open(config_path(), encoding='utf-8-sig') as f: d = json.load(f)
    except (OSError, ValueError): return {}
    return d if isinstance(d, dict) else {}


def write_config(d):
    path = config_path(); os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


class Ctx:
    """everything the survey touches in the outside world; tests replace each piece with a fake one"""
    def __init__(self, system=None, run_cmd=None, import_module=None, find=None, root=None, windows_instructions=None, user=None, host=None, home=None,
                 config=None, dxgi=None, dxcore=None, registry=None, memory=None, cores=None, pcie=None, cache_mb=None,
                 core_classes=None):
        self.system = system or platform.system()
        self.machine = platform.machine(); self.release = platform.release()
        self.run_cmd = run_cmd or _default_run_cmd
        self.import_module = import_module or _default_import
        self.find = find or _default_find
        self.root = root or os.path.abspath(os.sep)
        self.windows_instructions = windows_instructions
        self.user = user if user is not None else (os.environ.get('USERNAME') or os.environ.get('USER') or '')
        self.host = host if host is not None else platform.node()
        self.home = home if home is not None else os.path.expanduser('~')
        self.config = read_config() if config is None else config
        if dxgi is None:                                    # the video adapters through DXGI (Windows only; looked up on the spot)
            from hw_ai_probe.inventory import dxgi as _dxgi
            dxgi = (lambda: _dxgi.list_all()) if self.system == 'Windows' else (lambda: [])
        self.dxgi = dxgi
        if dxcore is None:                                  # DXCore (integrated? and the NPUs), looked up on the spot
            from hw_ai_probe.inventory import dxcore as _dxcore
            dxcore = (lambda: _dxcore.list_all()) if self.system == 'Windows' else (lambda: [])
        self.dxcore = dxcore
        self.registry = registry or _default_registry       # a Windows registry value (HKLM), or None
        self.memory = memory or _default_memory          # the RAM through the direct API (the same reading as get usage)
        self.cores = cores or _default_cores          # the physical CPU cores through the system API (or None)
        self.cache_mb = cache_mb or _default_cache          # the largest processor cache, in MB (or None)
        self.core_classes = core_classes or _default_classes   # {efficiency class: cores} (hybrid CPU), or None
        if pcie is None:                                    # the PCIe link of each device (Windows: cfgmgr32), by PnP id
            from hw_ai_probe.inventory import windows as _win
            pcie = _win.pcie_links if self.system == 'Windows' else (lambda: {})
        self.pcie = pcie
        self._accepted = {}
        self._probed = {}
        self._warnings_lock = threading.Lock()
        self.warnings = []                                    # the sources that failed or came back empty (the inventory does not degrade silently)

    def warn(self, source, issue, hint):
        """a system source failed or came back empty when it should not have: it goes into the inventory 'warnings', with what to do"""
        with self._warnings_lock:                            # the collectors run in threads
            if not any(a['source'] == source for a in self.warnings): self.warnings.append({'source': source, 'problem': issue, 'hint': hint})

    def python_for(self, backend, module, accepts=None):
        """the Python that has the backend module (or None): the variable, the configuration, the search. accepts: (code,
        function) — in the search, the environment only counts if the JSON that the code prints passes the function (the capability, not
        just the module name: an onnxruntime without DirectML does not serve directml)"""
        p = os.environ.get('HW_AI_PROBE_PYTHON_' + backend.upper()) or (self.config.get('backend_python') or {}).get(backend)
        if p: return p
        candidates = [sys.executable]                          # the current Python first: the library in the same environment as the runtime
        for folder in self.config.get('python_search') or []:
            candidates += sorted(x for rel in PYTHON_EXECUTABLES for x in glob.glob(os.path.join(glob.escape(folder), '*', *rel.split('/'))))
        for py in dict.fromkeys(candidates):
            if module not in self._probed.get(py, {}):       # probe again the module the cache does not have yet (and merge)
                mods = list(dict.fromkeys([*probed_modules(), module])) if py not in self._probed else [module]
                try: new_items = json.loads((self.run_cmd([py, '-I', '-c', PROBE, *mods], PROBE_TIMEOUT_S) or '').strip().splitlines()[-1])
                except (ValueError, IndexError): new_items = {}
                self._probed[py] = {**self._probed.get(py, {}), **{m: bool(new_items.get(m)) for m in mods}}
            if self._probed[py].get(module) and self._accepts(py, backend, accepts): return py
        return None

    def _accepts(self, py, backend, accepts):
        if not accepts: return True
        if (py, backend) not in self._accepted:
            try: v = json.loads((self.run_cmd([py, '-I', '-c', accepts[0]], PROBE_TIMEOUT_S) or '').strip().splitlines()[-1])
            except (ValueError, IndexError): v = None
            try: self._accepted[(py, backend)] = bool(v is not None and accepts[1](v))
            except Exception: self._accepted[(py, backend)] = False   # noqa: BLE001
        return self._accepted[(py, backend)]

    def in_other_python(self, backend, module, code, timeout=DEFAULT_TIMEOUT_S, accepts=None):
        """runs 'code' in the backend Python and returns the JSON of the last line (or None)"""
        py = self.python_for(backend, module, accepts)
        if not py: return None
        try: return json.loads((self.run_cmd([py, '-I', '-c', code], timeout) or '').strip().splitlines()[-1])   # -I: no current folder on the import path
        except (ValueError, IndexError): return None

    def filepath(self, rel): return os.path.join(self.root, *rel.split('/'))

    def resolve(self, rel):
        """the real path of rel (its links followed), relative to the root and with '/'; None when it does not exist or leaves the root"""
        root, real = os.path.realpath(self.root), os.path.realpath(self.filepath(rel))
        try: inside = os.path.commonpath([root, real]) == root
        except ValueError: return None                                      # Windows: another drive
        if not os.path.exists(real) or not inside: return None
        return os.path.relpath(real, root).replace(os.sep, '/')

    def read(self, rel):
        try:
            with open(self.filepath(rel), encoding='utf-8', errors='replace') as f: return f.read()
        except OSError: return None

    def list_all(self, rel):
        try: return sorted(os.listdir(self.filepath(rel)))
        except OSError: return []


def new_device(kind, **fields):
    """a device in the schema format (id is set at the end, by assign_ids)"""
    d = {'id': None, 'type': kind, 'identified': True, 'vendor': None, 'name': None, 'model': None, 'driver_version': None,
         'firmware_version': None, 'memory_mb': None, 'shared_memory': False, 'max_pcie_generation': None, 'max_pcie_lane_count': None,
         'instructions': [], 'precisions': [], 'backends': [], 'hint': None, 'raw': {}}
    d.update(fields); return d


def kind_by_text(text):
    """npu by generic words in the name (neural, npu, vpu…); None if the text does not say"""
    return 'npu' if text and _NPU_NAME.search(text) else None


def _default_registry(key, value):
    """HKLM\\<key>\\<value> through the standard library (winreg); off Windows or without access, None"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k: return winreg.QueryValueEx(k, value)[0]
    except (ImportError, OSError): return None


def _default_classes():
    if os.name != 'nt': return None                             # on Linux, the collector reads /sys directly (cpu_core, cpu_atom)
    from hw_ai_probe.inventory import windows
    return windows.cores_by_efficiency()


def largest_cache_mb():
    """the largest CPU cache of this machine in MB (the L3 on most), or None when the system does not say"""
    return _default_cache()


def _default_cache():
    """the largest processor cache of this machine, in MB (Windows: GetLogicalProcessorInformation; Linux: /sys), or None"""
    try:
        if os.name == 'nt':
            from hw_ai_probe.inventory import windows
            return windows.largest_cache_mb()
        from hw_ai_probe.inventory import linux
        def read(rel):
            try:
                with open(os.path.join(os.sep, *rel.split('/')), encoding='utf-8') as f: return f.read()
            except OSError: return None
        def list_all(rel):
            try: return os.listdir(os.path.join(os.sep, *rel.split('/')))
            except OSError: return []
        return linux.largest_cache_mb(read, list_all)
    except Exception: return None                               # noqa: BLE001


def _default_cores():
    if os.name != 'nt': return None
    from hw_ai_probe.inventory import windows
    return windows.physical_cores()


def _default_memory():
    from hw_ai_probe import usage                           # the direct reading lives in usage (a single one, DRY)
    return usage._memory()


def basic_cpu(ctx):
    """when the system did not answer: what the standard library knows"""
    name = platform.processor() or 'unknown CPU'
    return new_device('cpu', name=name, precisions=['fp32'], identified=False, raw={'thread_count': os.cpu_count()})


# ---------------- match what the plugin found with what the system listed ----------------
def _tokens(name):
    without = re.sub(r'\([^)]*\)', ' ', name or '')                    # (R), (TM), (iGPU)…
    return set(re.findall(r'[a-z0-9]+', without.lower()))


def names_match(a, b):
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and (ta <= tb or tb <= ta)


def _merge(a, b):
    return list(a) + [x for x in b if x not in a]


def _slot(d): return (d.get('raw') or {}).get('pci_slot')


def pair(found, cards):
    """for each card that one other source found ({'pci_slot', 'model', 'name'}), in order: (its position in `cards`, whether it is
    certain), or (None, False). By the PCI address, else the first free one of the same PCI model, of the equal name or of a matching
    one; not certain when another card fits as well: two identical cards without the address (ADR-0043)"""
    by_slot = {}
    for n, f in enumerate(found):
        at = [i for i, c in enumerate(cards) if f.get('pci_slot') and _slot(c) == f['pci_slot'] and i not in by_slot.values()]
        if at: by_slot[n] = at[0]
    pool = [i for i in range(len(cards)) if i not in by_slot.values()]           # who may be any of the others, taken by a guess or not
    out, taken = [], set()
    for n, f in enumerate(found):
        if n in by_slot: out.append((by_slot[n], True)); continue
        answer = (None, False)
        for same in (lambda c: f.get('model') and c['model'] == f['model'], lambda c: f.get('name') and c['name'] == f['name'],
                     lambda c: names_match(f.get('name'), c['name'])):
            fits = [i for i in pool if same(cards[i])]; free = [i for i in fits if i not in taken]
            if free: answer = (free[0], len(fits) == 1); taken.add(free[0]); break
        out.append(answer)
    return out


def integrate(devs, findings):
    """each plugin finding goes into the device of the same type and name (one device per finding of each backend, in order);
    what the system already said is not overwritten, lists are merged; what the system did not list becomes a new device.
    The only CPU of the system is the one a runtime lists, whatever name it gives it; one that the system did not identify takes that name.
    A finding with 'pci_slot' (its PCI address) goes to the card with it; when it could be of any of two identical cards, its backend
    comes without what tells the card in that runtime (OF_ONE_CARD): unknown, rather than possibly the other card's (ADR-0043, ADR-0044).
    A finding with 'all': True applies to every device of the type (the backend does not separate the adapters)."""
    groups = {}
    for a in findings: groups.setdefault((a['backend']['name'], a['type'], bool(a.get('all'))), []).append(a)
    for (_, kind, everyone), group in groups.items():
        cards = [d for d in devs if d['type'] == kind]
        if everyone:
            for a in group:
                for d in cards:
                    if a['backend'] not in d['backends']: d['backends'].append(dict(a['backend']))
            continue
        for a, (at, certain) in zip(group, pair(group, cards)): _add_finding(devs, a, cards, at, certain)


OF_ONE_CARD = ('index', 'device')        # the keys of a backend that say which of its cards the device is


def _has_twin(cards, at):
    """whether another of the cards is the same as cards[at]: the PCI model, or the name when the system does not say the model"""
    key = 'model' if cards[at]['model'] else 'name'
    return any(c[key] == cards[at][key] for i, c in enumerate(cards) if i != at)


def _add_finding(devs, a, cards, at, certain):
    """one finding into its device (cards[at]), into the only CPU, or as a new device (integrate)"""
    paired = at is not None
    if not paired and a['type'] == 'cpu' and len(cards) == 1 and a['backend']['name'] not in {b['name'] for b in cards[0]['backends']}: at = 0
    if at is None:
        new = new_device(a['type'], **{k: v for k, v in a.items() if k not in ('type', 'backend', 'all', 'pci_slot')})
        new['backends'] = [dict(a['backend'])]; devs.append(new); return
    d = cards[at]
    if d['type'] == 'cpu' and not d['identified'] and a.get('name'): d['name'] = a['name']   # the basic data only guess it
    for k in ('vendor', 'name', 'model', 'driver_version', 'firmware_version', 'memory_mb'):
        if d[k] in (None, '') and a.get(k) not in (None, ''): d[k] = a[k]
    for k in ('instructions', 'precisions'): d[k] = _merge(d[k], a.get(k) or [])
    if a.get('shared_memory') and d['type'] != 'cpu': d['shared_memory'] = True   # a GPU/NPU on system memory; the CPU's is the collector's
    if d['type'] != 'cpu': d['identified'] = True                 # a CPU with the basic data only keeps its warning
    unknown = paired and not certain and _has_twin(cards, at)
    d['backends'].append({k: v for k, v in a['backend'].items() if not (unknown and k in OF_ONE_CARD)})


def give_hints(devs, plugins):
    """an accelerator (gpu, npu) with no backend gets the hint of what to install, from the first plugin that knows (the vendor lives in the plugin).
    When that runtime already answered for another device, it is installed: the hint says it does not list this one instead. One listed
    only by runtimes that measure no compute (Vulkan, ADR-0024), or that were made for other chips (ADR-0035), gets what would give it
    TOPS and a score; its backends stay"""
    answered = {b['name'] for x in devs for b in x['backends']}
    for d in devs:
        if d['type'] not in ('gpu', 'npu') or d['backends'] or d['hint']: continue
        for name, mod in plugins:
            try: h = mod.hint(d) if hasattr(mod, 'hint') else None
            except Exception: h = None                              # noqa: BLE001 — a plugin that breaks does not break the inventory
            if h and name in answered:
                h = (f'{name} is installed but does not list this device (it may not support this generation): '
                     'update its driver, or use another runtime that supports it')
            if h: d['hint'] = h; break
    from hw_ai_probe.inventory import backends                          # the rule of who measures each chip (here: hints only)
    bw_only = backends.bandwidth_only(plugins)
    for d in devs:                                                       # no runtime that measures its compute (only Vulkan, or one not made for it)
        if d['type'] in ('gpu', 'npu') and d['backends'] and not d['hint'] and {b['name'] for b in backends.usable(d, plugins)} <= bw_only:
            d['hint'] = backends.compute_hint(d, plugins=plugins)


BUS_BITS = 8                            # Windows puts the PCI segment (domain) above the 8 bits of the bus


def pci_slot(bus, device, function):
    """the PCI address as Linux writes it ('0000:bb:dd.f'), from the numbers Windows gives"""
    return f'{bus >> BUS_BITS:04x}:{bus & (1 << BUS_BITS) - 1:02x}:{device:02x}.{function}'


def pci_order(slot):
    """the sort key of a PCI address ('0000:01:00.0'), the numbers in hexadecimal; without an address (None), after all of them"""
    return (0, tuple(int(x, 16) for x in re.findall(r'[0-9a-fA-F]+', slot))) if slot else (1, ())


def assign_ids(devs):
    """id = type.number; within the type, more dedicated memory first (shared memory counts as zero); on a tie (two identical
    cards), the PCI order (raw.pci_slot), and finally the order of entry. Reorders the list: cpu, gpu, npu, the rest."""
    def dedicated(d): return 0 if d['shared_memory'] else (d['memory_mb'] or 0)
    by_type = {}
    for i, d in enumerate(devs): by_type.setdefault(d['type'], []).append(((-dedicated(d), pci_order((d.get('raw') or {}).get('pci_slot')), i), d))
    kinds = [t for t in TYPE_ORDER if t in by_type] + [t for t in by_type if t not in TYPE_ORDER]
    devs[:] = []
    for t in kinds:
        for n, (_, d) in enumerate(sorted(by_type[t], key=lambda x: x[0])): d['id'] = f'{t}.{n}'; devs.append(d)


# ---------------- privacy ----------------
def _folder_variants(home):
    return {home, home.replace('\\', '/'), home.replace('/', '\\')} if home else set()


def sanitize(data, home=None, user=None, host=None):
    """the user folder becomes '~'; the user name becomes <user> and the computer name <host> (whole word), in all text"""
    home = os.path.expanduser('~') if home is None else home
    user = (os.environ.get('USERNAME') or os.environ.get('USER') or '') if user is None else user
    host = platform.node() if host is None else host
    folders = sorted((p for p in _folder_variants(home) if p), key=len, reverse=True)
    def word(text): return re.compile(r'(?<![A-Za-z0-9])' + re.escape(text) + r'(?![A-Za-z0-9])', re.I) if text and len(text) >= 3 else None
    r_user, r_host = word(user), word(host)

    def clean(v):
        if isinstance(v, str):
            for p in folders: v = re.sub(re.escape(p), lambda _: '~', v, flags=re.I)
            if r_user: v = r_user.sub('<user>', v)
            if r_host: v = r_host.sub('<host>', v)
            return v
        if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [clean(x) for x in v]
        return v
    return clean(data)
