"""Backend plugins: one module per backend in this folder, discovered on the fly. Each module has NAME and detect(ctx), which returns
a list of findings ({type, name, vendor, memory_mb, driver_version, instructions, precisions, shared_memory, backend: {name, ...}}) or None
when the tool/library does not exist. A plugin that breaks disappears without an error. This is the only place where vendor-specific
things may appear."""
import importlib, pkgutil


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
