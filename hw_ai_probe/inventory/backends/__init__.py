"""Backend plugins: one module per backend in this folder, discovered on the fly. Each module has NAME and detect(ctx), which returns
a list of findings ({type, name, vendor, memory_mb, driver_version, instructions, precisions, shared_memory, backend: {name, ...}}) or None
when the tool/library does not exist. A plugin that breaks disappears without an error. This is the only place where vendor-specific
things may appear."""
import importlib, pkgutil

AI_TYPES = ('cpu', 'gpu', 'npu')       # the types a plugin may measure (MEASURED_TYPES narrows it)


def discover():
    """[(name, module)] of every plugin in the folder (files that do not start with '_')"""
    out = []
    for m in pkgutil.iter_modules(__path__):
        if m.name.startswith('_'): continue
        try: mod = importlib.import_module(f'{__name__}.{m.name}')
        except Exception: continue                                  # noqa: BLE001 — a plugin that does not load disappears
        if hasattr(mod, 'detect'): out.append((getattr(mod, 'NAME', m.name), mod))
    return out


def _run_plugin(ctx, name, mod):
    """one plugin: its findings, or [] (a failure is reported as a warning)"""
    try: return mod.detect(ctx) or []
    except Exception as e:                                          # noqa: BLE001 — a failing plugin does not break the inventory, but warns
        if hasattr(ctx, 'warn'): ctx.warn(f'backend {name}', f'the plugin failed: {type(e).__name__}: {e}'[:200],
                                                'the devices are listed without this backend; check that its tool or module works')
        return []


def run_all(ctx):
    """each plugin waits for an outside program (nvidia-smi, vulkaninfo, another Python): they run at the same time; the order of
    the findings is the order of the plugins (the result does not depend on who finishes first)"""
    import concurrent.futures
    plugins = discover()
    if not plugins: return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(plugins)) as ex:
        results = list(ex.map(lambda p: _run_plugin(ctx, *p), plugins))
    return [a for r in results for a in r]


# ---------------- who measures each chip (the inventory hint and run benchmark ai use the same rule) ----------------
def accepts(mod, d):
    """whether this plugin's runtime was made for this chip: its type is in MEASURED_TYPES (without it, every AI type) and, when the
    plugin has can_measure(d), the plugin accepts it (the vendor a runtime runs on is known only by its plugin)"""
    return d['type'] in getattr(mod, 'MEASURED_TYPES', AI_TYPES) and (not hasattr(mod, 'can_measure') or mod.can_measure(d))


def measuring(d, plugins=None):
    """the backends whose plugin can measure this chip"""
    return [name for name, mod in (plugins if plugins is not None else discover()) if hasattr(mod, 'measure') and accepts(mod, d)]


def usable(d, plugins=None, asked=None):
    """the 'backends' entries of the chip without the runtimes that list it but were not made for it: those measure it only when
    asked for by name (asked: the runtimes of --backend; ADR-0035). An entry with no plugin here stays"""
    known = dict(plugins if plugins is not None else discover())
    return [b for b in d.get('backends') or [] if b['name'] in (asked or ()) or b['name'] not in known or accepts(known[b['name']], d)]


UNPLACED = {'problem': 'the system does not say which card of this runtime this device is',
            'hint': 'update the driver of the cards and this runtime, then: scan devices; with two identical cards, disable the other one to measure this one'}


def unplaced(target, mod):
    """the problem and the hint of a chip whose runtime finds a card by its index or name (INDEXED) when the inventory does not know it
    (target: None): measuring would guess the card (ADR-0043, ADR-0044). None when the runtime can find it"""
    return dict(UNPLACED) if target is None and getattr(mod, 'INDEXED', False) else None


def on_request_hint(d, plugins=None):
    """for a chip that nothing measured: the runtimes that list it but were not made for it, and how to ask for them; None without any"""
    own = usable(d, plugins)
    names = [b['name'] for b in d.get('backends') or [] if b not in own]
    return (f"{' and '.join(names)} can reach this chip but was not made for it: --backend {','.join(names)} measures it anyway, "
            'much slower than it is') if names else None


def foreign_hint(d, backend):
    """the warning of numbers taken by a runtime that was not made for this chip, and what measures it well; None when it was"""
    plugins = dict(discover())
    if backend not in plugins or accepts(plugins[backend], d): return None
    bw_only = bandwidth_only(); compute = [n for n in measuring(d) if n not in bw_only]
    listed = [b['name'] for b in d.get('backends') or [] if b['name'] in compute]
    return (f'{backend} was not made for this chip, so these numbers do not represent it: '
            + (f"measure it with --backend {','.join(listed)}" if listed else install_text(compute)))


def measure_hints(plugins=None):
    """{backend: what to install so that backend can measure}: the plugin's measure_hint(device) when it has one (the hint depends
    on the chip), else its MEASURE_HINT (one text for every chip)"""
    return {name: getattr(mod, 'measure_hint', None) or mod.MEASURE_HINT for name, mod in (plugins if plugins is not None else discover())
            if hasattr(mod, 'measure') and getattr(mod, 'MEASURE_HINT', None)}


def bandwidth_only(plugins=None):
    """backends whose plugin measures no compute (MEASURES without int8 nor fp16: no TOPS and no score, such as Vulkan; ADR-0024)"""
    return {name for name, mod in (plugins if plugins is not None else discover()) if hasattr(mod, 'measure')
            and getattr(mod, 'MEASURES', None) is not None and not {'int8', 'fp16'} & set(mod.MEASURES)}


def hint_text(d, hints, names):
    """the measuring hints of these backends for the chip (hints: {backend: text or function of the device}), joined"""
    return '; or '.join(dict.fromkeys(h(d) if callable(h) else h for h in (hints[n] for n in names)))


def install_text(names):
    """install one of these runtimes and point the library to it (an empty list: any AI runtime)"""
    backend = names[0] if len(names) == 1 else '<backend>'
    return (f"install {' or '.join(names) or 'an AI runtime'} in a Python environment and point the library to it: "
            f'hw-ai-probe set backend-python {backend} <python> (or set python-search <folder>)')


def compute_hint(d, hints=None, measured=(), plugins=None):
    """what gives TOPS and a score to a chip whose runtimes measure no compute (only bandwidth, such as Vulkan; ADR-0024): the
    measuring hint of the compute runtimes it lists that measured nothing, else the compute runtimes that can measure it; None
    when no runtime can"""
    plugins = plugins if plugins is not None else discover()
    hints = hints if hints is not None else measure_hints(plugins)
    bw_only = bandwidth_only(plugins)
    listed = [b['name'] for b in usable(d, plugins) if b['name'] in hints and b['name'] not in bw_only and b['name'] not in measured]
    if listed: return 'for TOPS and score: ' + hint_text(d, hints, listed)
    compute = [n for n in measuring(d, plugins) if n not in bw_only]
    return 'for TOPS and score, ' + install_text(compute) if compute else None
