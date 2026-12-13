"""Plugins de backend: um módulo por backend nesta pasta, descoberto na hora. Cada módulo tem NOME e detectar(ctx), que devolve
uma lista de achados ({type, name, vendor, memory_mb, driver_version, instructions, precisions, shared_memory, backend: {name, ...}}) ou None
quando a ferramenta/lib não existe. Um plugin que quebra some sem erro. É aqui (e só aqui) que o que é de fabricante pode aparecer."""
import importlib, pkgutil


def descobrir():
    """[(nome, módulo)] de todos os plugins da pasta (arquivos que não começam com '_')"""
    out = []
    for m in pkgutil.iter_modules(__path__):
        if m.name.startswith('_'): continue
        try: mod = importlib.import_module(f'{__name__}.{m.name}')
        except Exception: continue                                  # noqa: BLE001 — plugin que não carrega some
        if hasattr(mod, 'detectar'): out.append((getattr(mod, 'NOME', m.name), mod))
    return out


def _rodar(ctx, nome, mod):
    """um plugin: os achados dele, ou [] (o que quebra avisa)"""
    try: return mod.detectar(ctx) or []
    except Exception as e:                                          # noqa: BLE001 — o plugin que quebra não derruba o inventário, mas avisa
        if hasattr(ctx, 'avisar'): ctx.avisar(f'backend {nome}', f'the plugin failed: {type(e).__name__}: {e}'[:200],
                                                'the devices are listed without this backend; check that its tool or module works')
        return []


def rodar_todos(ctx):
    """cada plugin espera um programa de fora (nvidia-smi, vulkaninfo, outro Python): rodam ao mesmo tempo; a ordem dos
    achados é a dos plugins (o resultado não depende de quem termina primeiro)"""
    import concurrent.futures
    plugins = descobrir()
    if not plugins: return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(plugins)) as ex:
        resultados = list(ex.map(lambda p: _rodar(ctx, *p), plugins))
    return [a for r in resultados for a in r]
