"""How much of its own memory a card really gives (run benchmark vram): blocks are kept on the card until the system moves them to
the RAM (spill) or refuses the next one. The declared size does not answer it: the system, the screen and other programs take a
part, and some systems go on past the limit in silence, many times slower (ADR-0027)."""
from hw_ai_probe import ai, chips, usage
from hw_ai_probe.console import Error

TIME_LIMIT_S = 600
SPILL_SHARE = 0.5                # reading everything kept at less than this share of the best rate: part of it left the card
RUNTIME_COMMIT_MB = 2200         # commit the job takes besides the size of the card: 10.0 GB fell on a card of 8188 MB (ADR-0038)
EMPTY = {'memory_mb': None, 'free_memory_mb': None, 'usable_memory_mb': None, 'limited_by': None, 'memory_bandwidth_gb_s': None,
         'spill_bandwidth_gb_s': None}


def has_own_memory(d): return d['type'] != 'cpu' and not ai.uses_ram(d)


def commit_needed_mb(card_mb):
    """the commit that must be free to fill a card of this size: the card, the runtime and a headroom for the other programs"""
    return card_mb + RUNTIME_COMMIT_MB + ai.MEMORY_HEADROOM_MB


def no_room(card_mb, commit_mb):
    """the problem and the hint of a card that is not filled because the system could not promise that much memory, or None. Only the
    commit counts, not the free RAM: a card bigger than the RAM is filled where the system has no limit of commit (ADR-0038)"""
    needed = commit_needed_mb(card_mb)
    if commit_mb is None or commit_mb >= needed: return None
    return {'problem': f'not enough free commit (memory the system promises to programs) to fill the card: its {card_mb} MB need about '
                       f'{needed} MB and {commit_mb} MB are free',
            'hint': 'close programs to free memory (hw-ai-probe get processes shows which ones hold it) or increase the '
                    'page file, and run it again'}


def summary(m):
    """the row of the card from the steps of its job ([{'held_mb', 'bandwidth_gb_s', 'checked'}], in order)"""
    if m.get('problem'): return m
    steps = m.get('steps') or []; good, best, spilled = [], 0.0, None
    for s in steps:
        if not s['checked']: break
        best = max(best, s['bandwidth_gb_s'])
        if s['bandwidth_gb_s'] < SPILL_SHARE * best or s['held_mb'] > (m.get('memory_mb') or s['held_mb']): spilled = s; break   # past the card's size, part of it is elsewhere
        good.append(s)
    tests = [{'held_memory_mb': s['held_mb'], 'bandwidth_gb_s': s['bandwidth_gb_s'], 'checked': s['checked']} for s in steps]
    if not good: return {'problem': 'the first block did not match what was written', 'hint': 'run it again; if it repeats, the card or its '
                         'driver is failing', 'tests': tests}
    wrong = any(not s['checked'] for s in steps)
    limit = 'wrong data' if wrong else 'spill' if spilled else m.get('ended') or 'size'
    return {'memory_mb': m.get('memory_mb'), 'free_memory_mb': m.get('free_memory_mb'), 'usable_memory_mb': good[-1]['held_mb'],
            'limited_by': limit, 'memory_bandwidth_gb_s': round(max(s['bandwidth_gb_s'] for s in good), 1),
            'spill_bandwidth_gb_s': spilled['bandwidth_gb_s'] if spilled else None, 'checked': not wrong, 'tests': tests,
            'check': f"the sum of every block kept, read at each of {len(steps)} steps, " + ('did not match what was written' if wrong else
                     'matched what was written')}


def measure(inv, ctx, devices=None, backends=None, plugins=None, commit_mb=usage.commit_available_mb, **conditions):
    """fills each card that has memory of its own; a chip that shares the RAM is refused when asked for by name"""
    plugins = plugins if plugins is not None else chips.job_plugins('vram')
    known = {d['id']: d for d in inv.get('devices') or []}
    shared = [i for i in devices or [] if i in known and not has_own_memory(known[i])]
    if shared: raise Error(f'{shared[0]} has no memory of its own: it uses the system RAM', 'measure the RAM with: run benchmark memory')
    if not any(has_own_memory(d) for d in known.values() if d['type'] in ai.AI_TYPES):
        raise Error('no device of this machine has memory of its own', 'the chips here use the system RAM: run benchmark memory')
    chips.check_backends(inv, devices or [d['id'] for d in known.values() if d['type'] in ai.AI_TYPES and has_own_memory(d)] if backends else None,
                         plugins, backends)
    def chip(d):
        def run(cmd, backend, target):
            return no_room(d['memory_mb'], commit_mb()) or summary(chips.run_job(ctx, cmd, TIME_LIMIT_S, 'memory'))
        return chips.on_a_runtime(ctx, d, 'vram', plugins, backends, [str(ai.measure_limit_s(TIME_LIMIT_S)), str(SPILL_SHARE)], run)
    return chips.run('vram', inv, chip, EMPTY, devices, only=has_own_memory, **conditions)
