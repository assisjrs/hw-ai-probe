"""Linux: /proc/cpuinfo (as flags são as instruções), /proc/meminfo, /sys/class/drm, /sys/class/accel, /sys/block,
/proc/asound/cards e, se existir, o lspci (nomes e fabricantes; aceleradores e áudio sem driver). Limites sem dependência: sem root não há
os módulos de memória (dmidecode), então 'modules' fica vazio; sem lspci, GPU/NPU entram com os ids PCI no lugar do nome.
Os caminhos são lidos a partir de ctx.raiz, para os testes usarem uma árvore falsa."""
import os, re

from hw_ai_probe.inventory import instructions
from hw_ai_probe.inventory.common import cpu_basica, dispositivo

MB = 1048576
BYTES_POR_SETOR = 512
IGNORADOS_BLOCO = ('loop', 'ram', 'zram', 'dm-', 'md', 'sr', 'fd', 'nbd')
CLASSE_GPU, CLASSE_ACELERADOR, CLASSE_AUDIO = '03', '12', '04'          # o início do código de classe PCI


def _chave_valor(texto, sep=':'):
    d = {}
    for linha in texto.splitlines():
        if sep in linha:
            k, v = linha.split(sep, 1); d.setdefault(k.strip(), v.strip())
    return d


def _cpu(ctx):
    txt = ctx.ler('proc/cpuinfo')
    if not txt: return cpu_basica(ctx)
    blocos = [b for b in re.split(r'\n\s*\n', txt) if b.strip()]
    d = _chave_valor(blocos[0])
    threads = len(re.findall(r'^processor\s*:', txt, re.M)) or None
    flags = (d.get('flags') or d.get('Features') or '').split()
    inst = instructions.de_flags(flags)
    modelo = f"Family {d['cpu family']} Model {d.get('model', '?')} Stepping {d.get('stepping', '?')}" if 'cpu family' in d else None
    return dispositivo('cpu', name=d.get('model name') or d.get('Hardware') or d.get('Processor'), vendor=d.get('vendor_id') or d.get('CPU implementer'),
                       model=modelo, instructions=inst, precisions=instructions.precisoes_cpu(inst),
                       raw={'core_count': int(d['cpu cores']) if d.get('cpu cores', '').isdigit() else None, 'thread_count': threads,
                            'base_clock_mhz': _clock_base(ctx), 'cache_mb': cache_maior_mb(ctx.ler, ctx.listar), **_hibrida(ctx)})


def _faixa(texto):
    """'0-11,16' → {0, …, 11, 16} (as listas de CPUs do /sys)"""
    out = set()
    for parte in (texto or '').strip().split(','):
        if '-' in parte: a, b = parte.split('-'); out |= set(range(int(a), int(b) + 1))
        elif parte.strip().isdigit(): out.add(int(parte))
    return out


def _hibrida(ctx):
    """numa CPU híbrida, os núcleos de desempenho (/sys/devices/cpu_core/cpus) e os eficientes (cpu_atom e, quando há,
    cpu_lowpower), contando núcleos físicos pelos irmãos de cada CPU (topology/thread_siblings_list); {} fora dela"""
    def nucleos(lista):
        return len({(ctx.ler(f'sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list') or str(c)).strip() for c in lista})
    p = _faixa(ctx.ler('sys/devices/cpu_core/cpus'))
    e = _faixa(ctx.ler('sys/devices/cpu_atom/cpus')) | _faixa(ctx.ler('sys/devices/cpu_lowpower/cpus'))
    return {'performance_core_count': nucleos(p), 'efficient_core_count': nucleos(e)} if p and e else {}


def cache_maior_mb(ler, listar):
    """o maior cache do processador (o L3, em geral) pelo /sys (cpu0/cache/index*/size: '24576K', '32M'), em MB, ou None"""
    base = 'sys/devices/system/cpu/cpu0/cache'; tamanhos = []
    for d in listar(base) or []:
        m = re.fullmatch(r'\s*(\d+)\s*([KMG]?)\s*', ler(f'{base}/{d}/size') or '')
        if m: tamanhos.append(int(m.group(1)) * {'': 1 / 2 ** 20, 'K': 1 / 1024, 'M': 1, 'G': 1024}[m.group(2)])
    return round(max(tamanhos), 1) if tamanhos else None


def _clock_base(ctx):
    """o clock base da CPU (o cpufreq do intel_pstate dá base_frequency, em kHz); o máximo (turbo) não serve: fica None"""
    v = (ctx.ler('sys/devices/system/cpu/cpu0/cpufreq/base_frequency') or '').strip()
    return int(v) // 1000 if v.isdigit() else None


def _memoria(ctx):
    m = re.search(r'^MemTotal:\s+(\d+)\s*kB', ctx.ler('proc/meminfo') or '', re.M)
    return {'memory_mb': int(m.group(1)) // 1024 if m else None, 'modules': []}


# ---------------- lspci -mm -D -nn ----------------
def _lspci(ctx):
    """{slot: {class, class_code, vendor, name}}; vazio se não há lspci"""
    if not ctx.achar('lspci'): return {}
    saida = ctx.roda(['lspci', '-mm', '-D', '-nn']) or ''
    out = {}
    for linha in saida.splitlines():
        campos = re.findall(r'"([^"]*)"', linha)
        if len(campos) < 3 or not linha.split(): continue
        cod = re.search(r'\[([0-9a-f]{4})\]\s*$', campos[0])
        def limpa(t):
            t = re.sub(r'\s*\[[0-9a-f]{4}\]\s*$', '', t); m = re.match(r'^.*?\[(.+)\]$', t)
            return m.group(1) if m else t
        out[linha.split()[0]] = {'class': campos[0], 'class_code': cod.group(1) if cod else '', 'vendor': limpa(campos[1]), 'name': limpa(campos[2])}
    return out


def _hex(ctx, rel):
    t = (ctx.ler(rel) or '').strip().lower()
    return t[2:] if t.startswith('0x') else t or None


def _pci_sysfs(ctx, dir_dispositivo):
    uevent = _chave_valor(ctx.ler(dir_dispositivo + '/uevent') or '', '=')
    return {'vid': _hex(ctx, dir_dispositivo + '/vendor'), 'did': _hex(ctx, dir_dispositivo + '/device'), 'driver': uevent.get('DRIVER'),
            'slot': uevent.get('PCI_SLOT_NAME'), 'class': _hex(ctx, dir_dispositivo + '/class')}


def _por_pci(ctx, dirs, tipo, classe_pci, lspci):
    """dispositivos de um tipo vindos do sysfs, enriquecidos (e completados) pelo lspci; chave = endereço PCI"""
    achados = {}
    for n, rel in enumerate(dirs):
        p = _pci_sysfs(ctx, rel)
        if tipo == 'gpu' and p['class'] and not p['class'].startswith(CLASSE_GPU): continue
        vram = (ctx.ler(rel + '/mem_info_vram_total') or '').strip()
        achados[p['slot'] or f'sys{n}'] = (p, int(vram) // MB if vram.isdigit() else None, rel)
    for slot, l in lspci.items():
        if l['class_code'][:2] == classe_pci and slot not in achados: achados[slot] = (None, None, None)
    out = []
    for slot, (p, mem, rel) in achados.items():
        l = lspci.get(slot)
        vid, did = (p or {}).get('vid'), (p or {}).get('did')
        nome = l['name'] if l else (f'PCI {vid}:{did}' if vid else None)
        raw = {'driver': (p or {}).get('driver'), 'pci_slot': slot if not slot.startswith('sys') else None, 'pci_class': l['class'] if l else None}
        drv = (p or {}).get('driver')                                 # a versão do módulo do driver, quando o módulo diz
        versao = ((ctx.ler(f'sys/module/{drv}/version') or '').strip() or None) if drv else None
        dirs_link = [d for d in (rel, None if slot.startswith('sys') else f'sys/bus/pci/devices/{slot}') if d]
        ger, pistas = link_pcie(ctx.ler, dirs_link, 'max')                         # o link PCIe máximo
        out.append(dispositivo(tipo, name=nome, vendor=l['vendor'] if l else None, memory_mb=mem, driver_version=versao,
                               model=f'pci:{vid}:{did}' if vid and did else None, raw=raw,   # a classe PCI/sysfs já diz o que é: identificado
                               max_pcie_generation=ger, max_pcie_lane_count=pistas))
    return out


GERACOES_PCIE = {'2.5': 1, '5.0': 2, '5': 2, '8.0': 3, '8': 3, '16.0': 4, '16': 4, '32.0': 5, '32': 5, '64.0': 6, '64': 6}


def geracao_pcie(texto):
    """'16.0 GT/s PCIe' → 4 (a geração pela velocidade do link); desconhecida → None"""
    m = re.match(r'\s*([\d.]+)\s*GT/s', texto or '')
    return GERACOES_PCIE.get(m.group(1)) if m else None


def link_pcie(ler, dirs, qual):
    """(geração, pistas) do link 'max' ou 'current' de um dispositivo PCI, no primeiro diretório do sysfs que diz"""
    for d in dirs:
        ger = geracao_pcie(ler(f'{d}/{qual}_link_speed'))
        pistas = (ler(f'{d}/{qual}_link_width') or '').strip()
        if ger or pistas.isdigit(): return ger, (int(pistas) or None) if pistas.isdigit() else None
    return None, None


def _gpus(ctx, lspci):
    dirs = [f'sys/class/drm/{c}/device' for c in ctx.listar('sys/class/drm') if re.fullmatch(r'card\d+', c)]
    return _por_pci(ctx, dirs, 'gpu', CLASSE_GPU, lspci)


def _aceleradores(ctx, lspci):
    dirs = [f'sys/class/accel/{c}/device' for c in ctx.listar('sys/class/accel') if re.fullmatch(r'accel\d+', c)]
    return _por_pci(ctx, dirs, 'npu', CLASSE_ACELERADOR, lspci)


def _audio(ctx, lspci):
    cartoes = []
    for linha in (ctx.ler('proc/asound/cards') or '').splitlines():
        m = re.match(r'^\s*\d+\s+\[[^\]]*\]:\s*(.+?)\s+-\s+(.+?)\s*$', linha)
        if m: cartoes.append({'name': m.group(2), 'vendor': None})
    if cartoes: return cartoes
    return [{'name': l['name'], 'vendor': l['vendor']} for l in lspci.values() if l['class_code'][:2] == CLASSE_AUDIO]


def _barramento(ctx, nome):
    if nome.startswith('nvme'): return 'nvme'
    if nome.startswith('mmcblk'): return 'mmc'
    try: rel = os.path.relpath(os.path.realpath(ctx.caminho('sys/block/' + nome)), os.path.realpath(ctx.raiz)).replace('\\', '/')
    except ValueError: return 'unknown'
    return 'usb' if '/usb' in rel else 'sata' if '/ata' in rel else 'virtio' if 'virtio' in rel else 'unknown'


def _discos(ctx):
    out = []
    for nome in ctx.listar('sys/block'):
        if nome.startswith(IGNORADOS_BLOCO): continue
        setores = (ctx.ler(f'sys/block/{nome}/size') or '').strip()
        rot = (ctx.ler(f'sys/block/{nome}/queue/rotational') or '').strip()
        out.append({'model': (ctx.ler(f'sys/block/{nome}/device/model') or '').strip() or nome,
                    'size_gb': round(int(setores) * BYTES_POR_SETOR / 1e9, 1) if setores.isdigit() else None,
                    'type': {'0': 'ssd', '1': 'hdd'}.get(rot, 'unknown'), 'bus': _barramento(ctx, nome)})
    return out


def coletar(ctx):
    lspci = _lspci(ctx)
    return {'devices': [_cpu(ctx)] + _gpus(ctx, lspci) + _aceleradores(ctx, lspci), 'memory': _memoria(ctx), 'disks': _discos(ctx), 'audio': _audio(ctx, lspci)}
