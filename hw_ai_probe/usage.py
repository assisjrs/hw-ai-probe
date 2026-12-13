"""O uso agora de cada acelerador e da RAM. Sem estado e sem dependência.

  ler() → [{'device', 'name', 'utilization_pct', 'memory_used_mb', 'shared_memory_used_mb', 'memory_mb', 'temperature_c', 'clock_mhz'}]: a RAM primeiro
          ('memory'), a CPU ('cpu.0'), depois cada GPU e NPU com o id genérico (gpu.0…, npu.0…); o que o sistema não diz é null
Windows: os contadores de desempenho das GPUs (os mesmos do Gerenciador de Tarefas; cobrem a GPU integrada e o NPU), casados com o
DXGI pelo LUID (o nome e a memória dedicada); o uso de um adaptador é o do motor mais ocupado (a soma dos processos em cada motor);
o NPU é o adaptador com motor 'neural'. Os ids seguem a regra do inventário (dentro do tipo, mais memória dedicada primeiro; a
integrada conta zero). Os contadores pela API PDH com os nomes em inglês (PdhAddEnglishCounter: valem em qualquer idioma do
Windows; o Get-Counter falhava num Windows em português); a CPU (uso, clock = frequência × % de desempenho, temperatura = a zona
térmica ACPI mais quente, quando existe); a temperatura e o clock das GPUs pelos plugins (casados pelo nome). Linux: a CPU pelo
/proc/stat, cpufreq e hwmon; cada GPU/NPU do inventário com o uso dos plugins. O uso por processo de uma GPU com CUDA: gpu_usage.ler_agora()."""
import ctypes, functools, os, platform, re, time

from hw_ai_probe.inventory import common, dxcore as _dxcore, dxgi as _dxgi

MB = 1048576
INTEGRADA_MB = 512                     # como no inventário: menos memória dedicada que isso (com compartilhada) é integrada
CONTADORES = (r'\GPU Engine(*)\Utilization Percentage', r'\GPU Adapter Memory(*)\Dedicated Usage', r'\GPU Adapter Memory(*)\Shared Usage',
              r'\Processor Information(_Total)\Processor Frequency', r'\Processor Information(_Total)\% Processor Performance',
              r'\Processor Information(_Total)\% Processor Utility', r'\Thermal Zone Information(*)\Temperature')
JANELA_CONTADORES_S = 0.5          # os contadores de taxa (uso, desempenho) pedem duas coletas com um intervalo
JANELA_STAT_S = 0.2                # Linux: duas leituras do /proc/stat
KELVIN = 273.15
SENSORES_CPU = ('coretemp', 'k10temp', 'zenpower', 'cpu_thermal', 'x86_pkg_temp', 'soc_thermal', 'cpu-thermal')
SEM_TEMPO = {'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None}   # + o link PCIe atual
PDH_MORE_DATA = 0x800007D2
PDH_FMT_DOUBLE = 0x200
TENTATIVAS_PDH = 3                 # as instâncias por processo mudam entre medir o buffer e ler


def _pdh():
    """a pdh.dll com as assinaturas de cada função (32 e 64 bits: os handles e o DWORD_PTR têm o tamanho do ponteiro)"""
    from ctypes import wintypes
    pdh = ctypes.WinDLL('pdh'); H = wintypes.HANDLE
    for nome, args in (('PdhOpenQueryW', [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(H)]),
                       ('PdhAddEnglishCounterW', [H, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(H)]),
                       ('PdhCollectQueryData', [H]), ('PdhCloseQuery', [H]),
                       ('PdhGetFormattedCounterArrayW', [H, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p])):
        f = getattr(pdh, nome); f.argtypes = args; f.restype = ctypes.c_long
    return pdh


def _array_pdh(pdh, h):
    """o buffer e o número de itens de um contador com (*); se as instâncias mudaram entre medir e ler, mede e lê de novo"""
    from ctypes import wintypes
    for _ in range(TENTATIVAS_PDH):
        tam, n = wintypes.DWORD(0), wintypes.DWORD(0)
        pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE, ctypes.byref(tam), ctypes.byref(n), None)
        if not tam.value: return None
        buf = ctypes.create_string_buffer(tam.value)
        r = pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE, ctypes.byref(tam), ctypes.byref(n), ctypes.cast(buf, ctypes.c_void_p)) & 0xFFFFFFFF
        if r == 0: return buf, n.value
        if r != PDH_MORE_DATA: return None
    return None


def contadores_pdh():
    """as amostras [{'c': o contador, 'i': a instância, 'v': o valor}] pela API PDH, com os nomes em inglês (qualquer idioma)"""
    from ctypes import wintypes
    class _Valor(ctypes.Structure): _fields_ = [('status', wintypes.DWORD), ('valor', ctypes.c_double)]
    class _Item(ctypes.Structure): _fields_ = [('nome', wintypes.LPWSTR), ('v', _Valor)]
    try: pdh = _pdh()
    except (AttributeError, OSError): return []
    q = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)) != 0: return []
    try:
        hs = {}
        for c in CONTADORES:
            h = ctypes.c_void_p()
            if pdh.PdhAddEnglishCounterW(q, c, 0, ctypes.byref(h)) == 0: hs[c.split('\\')[-1].lower()] = h
        pdh.PdhCollectQueryData(q); time.sleep(JANELA_CONTADORES_S); pdh.PdhCollectQueryData(q)
        out = []
        for nome, h in hs.items():
            lido = _array_pdh(pdh, h)
            if not lido: continue
            buf, n = lido
            itens = ctypes.cast(buf, ctypes.POINTER(_Item))
            out += [{'c': nome, 'i': (itens[k].nome or '').lower(), 'v': itens[k].v.valor} for k in range(n) if itens[k].v.status in (0, 1)]
        return out
    finally: pdh.PdhCloseQuery(q)


def cpu_windows(amostras):
    """o uso, o clock (frequência × % de desempenho) e a temperatura (a zona térmica mais quente) da CPU pelas amostras"""
    def v(c): return next((a['v'] for a in amostras or [] if a.get('c') == c and a.get('i') == '_total'), None)
    freq, desemp, util = v('processor frequency'), v('% processor performance'), v('% processor utility')
    zonas = [a['v'] for a in amostras or [] if a.get('c') == 'temperature' and a.get('v')]
    return {'utilization_pct': round(min(100.0, util), 1) if util is not None else None,
            'clock_mhz': round(freq * desemp / 100) if freq and desemp else None,
            'temperature_c': round(max(zonas) - KELVIN, 1) if zonas else None}


def _numero(caminho, escala=1):
    try:
        with open(caminho, encoding='utf-8') as f: return int(f.read().split()[0]) / escala
    except (OSError, ValueError, IndexError): return None


def cpu_linux(raiz='/', ler_stat=None):
    """o uso (duas leituras do /proc/stat), o clock (a média do cpufreq) e a temperatura (o sensor da CPU no hwmon)"""
    real = ler_stat is None
    def _stat():
        with open(os.path.join(raiz, 'proc', 'stat'), encoding='utf-8') as f: return f.readline()
    ler_linha = ler_stat or _stat
    util = None
    try:
        a = [int(x) for x in ler_linha().split()[1:9]]                  # guest e guest_nice já estão em user e nice
        if real: time.sleep(JANELA_STAT_S)
        b = [int(x) for x in ler_linha().split()[1:9]]
        total, ocioso = sum(b) - sum(a), (b[3] + b[4]) - (a[3] + a[4])
        util = round(100 * (1 - ocioso / total), 1) if total > 0 else None
    except (OSError, ValueError, IndexError): pass
    base = os.path.join(raiz, 'sys', 'devices', 'system', 'cpu')
    try: nucleos = [d for d in os.listdir(base) if re.fullmatch(r'cpu\d+', d)]
    except OSError: nucleos = []
    clocks = [c for c in (_numero(os.path.join(base, d, 'cpufreq', 'scaling_cur_freq'), 1000) for d in nucleos) if c]
    temps = []
    hw = os.path.join(raiz, 'sys', 'class', 'hwmon')
    try: sensores = os.listdir(hw)
    except OSError: sensores = []
    for s_ in sensores:
        try:
            with open(os.path.join(hw, s_, 'name'), encoding='utf-8') as f: nome = f.read().strip()
        except OSError: continue
        if nome not in SENSORES_CPU: continue
        temps += [t for t in (_numero(os.path.join(hw, s_, a), 1000) for a in os.listdir(os.path.join(hw, s_)) if re.fullmatch(r'temp\d+_input', a)) if t]
    return {'utilization_pct': util, 'clock_mhz': round(sum(clocks) / len(clocks)) if clocks else None,
            'temperature_c': round(max(temps), 1) if temps else None}


def _nome_cpu():
    if os.name == 'nt': return common._registro_padrao(r'HARDWARE\DESCRIPTION\System\CentralProcessor\0', 'ProcessorNameString')
    try:
        with open('/proc/cpuinfo', encoding='utf-8') as f:
            return next((l.split(':', 1)[1].strip() for l in f if l.lower().startswith('model name')), None)
    except OSError: return None


def _linha_cpu(c):
    return {'device': 'cpu.0', 'name': (_nome_cpu() or '').strip() or None, 'utilization_pct': c.get('utilization_pct'), 'memory_used_mb': None,
            'shared_memory_used_mb': None, 'memory_mb': None, 'temperature_c': c.get('temperature_c'), 'clock_mhz': c.get('clock_mhz'),
            'pcie_generation': None, 'pcie_lane_count': None}
_LUID = re.compile(r'luid_(0x[0-9a-f]+_0x[0-9a-f]+)', re.I)
_MOTOR = re.compile(r'(phys_\d+_eng_\d+)_engtype_(\w*)', re.I)


def adaptadores(amostras):
    """{luid: {utilization_pct, memory_used_mb, shared_memory_used_mb, neural}} a partir das amostras dos contadores"""
    motores, out = {}, {}
    for a in amostras or []:
        m = _LUID.search(a.get('i') or '')
        if not m: continue
        luid = m.group(1).lower(); x = out.setdefault(luid, {'utilization_pct': 0.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 0, 'neural': False})
        c, v = (a.get('c') or '').lower(), a.get('v') or 0
        if c == 'utilization percentage':
            e = _MOTOR.search(a['i'])
            if e:
                chave = (luid, e.group(1)); motores[chave] = motores.get(chave, 0.0) + v
                if e.group(2).lower() == 'neural': x['neural'] = True
        elif c == 'dedicated usage': x['memory_used_mb'] = round(v / MB)
        elif c == 'shared usage': x['shared_memory_used_mb'] = round(v / MB)
    for (luid, _), v in motores.items(): out[luid]['utilization_pct'] = round(min(100.0, max(out[luid]['utilization_pct'], v)), 1)
    return out


VAZIO = {'utilization_pct': None, 'memory_used_mb': None, 'shared_memory_used_mb': None, 'neural': False}   # sem contador: não se sabe


def dispositivos(adapt, adaptadores_dxgi, dxcore=None):
    """os adaptadores com o id genérico e o nome: as GPUs pelo DXGI (todas: os ids são os do inventário mesmo sem contador; o de
    software fica fora; integrada pelo DXCore), os NPUs pelo motor neural (o nome pelo DXCore)"""
    from hw_ai_probe.inventory.windows import integrada
    core = {(x.get('luid') or '').lower(): x for x in dxcore or []}
    por_luid = {(a.get('luid') or '').lower(): a for a in adaptadores_dxgi or [] if not a.get('software')}
    def dedicada(a): return 0 if integrada(a, core) else (a.get('dedicated_mb') or 0)
    gpus = sorted(por_luid.values(), key=lambda a: (-dedicada(a), a.get('index', 0)))
    software = {(a.get('luid') or '').lower() for a in adaptadores_dxgi or [] if a.get('software')}
    npus = sorted(l for l, x in adapt.items() if x['neural'] and l not in por_luid and l not in software)
    def linha(dev, nome, x, total):
        return {'device': dev, 'name': nome, 'utilization_pct': x['utilization_pct'], 'memory_used_mb': x['memory_used_mb'],
                'shared_memory_used_mb': x['shared_memory_used_mb'], 'memory_mb': total, **SEM_TEMPO}
    out = [linha(f'gpu.{n}', a['name'], adapt.get(a['luid'].lower(), VAZIO), a.get('dedicated_mb') if dedicada(a) else None) for n, a in enumerate(gpus)]
    return out + [linha(f'npu.{n}', (core.get(l) or {}).get('name'), adapt[l], None) for n, l in enumerate(npus)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def _memoria():
    """{'memory_mb', 'memory_available_mb'} da RAM do sistema (Windows: GlobalMemoryStatusEx; Linux: /proc/meminfo)"""
    if os.name == 'nt':
        m = _MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): return {'memory_mb': round(m.ullTotalPhys / MB), 'memory_available_mb': round(m.ullAvailPhys / MB)}
        return {'memory_mb': None, 'memory_available_mb': None}
    try:
        with open('/proc/meminfo', encoding='utf-8') as f: kv = {l.split(':')[0]: int(l.split()[1]) for l in f if len(l.split()) >= 2}
    except (OSError, ValueError): return {'memory_mb': None, 'memory_available_mb': None}
    return {'memory_mb': kv.get('MemTotal', 0) // 1024 or None, 'memory_available_mb': kv.get('MemAvailable', 0) // 1024 or None}


def _pelos_plugins(inventory, leituras, ler_sys=None):
    """fora do Windows, cada GPU e NPU do inventário com o uso que o plugin do backend dela leu (casando backend e
    índice); sem leitura, a linha aparece com o uso desconhecido (null): o dispositivo existe, o número é que falta"""
    ler_sys = ler_sys or _ler_do_sistema
    por = {(l['backend'], l['index']): l for l in leituras}
    out = []
    for d in inventory.get('devices') or []:
        if d['type'] not in ('gpu', 'npu'): continue
        l = next((por[(b['name'], b.get('index'))] for b in d.get('backends') or [] if (b['name'], b.get('index')) in por), {})
        out.append({'device': d['id'], 'name': d['name'], 'utilization_pct': l.get('utilization_pct'), 'memory_used_mb': l.get('memory_used_mb'),
                    'shared_memory_used_mb': None, 'memory_mb': l.get('memory_mb'), 'temperature_c': l.get('temperature_c'), 'clock_mhz': l.get('clock_mhz'),
                    'pcie_generation': None, 'pcie_lane_count': None})
        slot = (d.get('raw') or {}).get('pci_slot')
        if slot:
            from hw_ai_probe.inventory import linux as _linux
            ger, pistas = _linux.link_pcie(ler_sys, [f'sys/bus/pci/devices/{slot}'], 'current')
            out[-1].update(pcie_generation=ger, pcie_lane_count=pistas)
    return out


def _ler_do_sistema(rel):
    """um arquivo do sistema pelo caminho relativo à raiz (sys/…, proc/…); sem ele, None"""
    try:
        with open(os.path.join(os.sep, *rel.split('/')), encoding='utf-8') as f: return f.read()
    except OSError: return None


def _com_link(linhas, adaptadores_dxgi, links):
    """o link PCIe atual de cada GPU do Windows, casando fabricante e modelo do DXGI com o id PnP; duas placas iguais ficam
    sem (não dá para saber qual é qual: desconhecido em vez de talvez errado)"""
    for x in linhas:
        a = next((a for a in adaptadores_dxgi if a.get('name') == x.get('name') and not a.get('software')), None)
        if not a or not a.get('vendor_id') or not a.get('device_id'): continue
        prefixo = f"PCI\\VEN_{a['vendor_id']}&DEV_{a['device_id']}".upper()
        achados = [l for pnp, l in links.items() if pnp.startswith(prefixo)]
        if len(achados) == 1: x.update(pcie_generation=achados[0].get('generation'), pcie_lane_count=achados[0].get('lane_count'))
    return linhas


def _com_temperatura(linhas, leituras):
    """a temperatura e o clock de cada GPU pelo plugin que lê a placa (casando pelo nome; cada leitura serve uma placa só:
    duas placas iguais ficam cada uma com a sua, na ordem)"""
    livres = list(leituras)
    for x in linhas:
        l = next((l for l in livres if l.get('name') and common.nomes_casam(l['name'], x.get('name'))), None)
        if l: livres.remove(l); x.update(temperature_c=l.get('temperature_c'), clock_mhz=l.get('clock_mhz'))
    return linhas


@functools.lru_cache(maxsize=1)
def _inventario_do_processo():
    """fora do Windows o get usage precisa do inventário só para os ids; uma vez por processo (um monitor em laço
    não refaz os plugins a cada leitura; uma placa ligada depois aparece no próximo processo)"""
    from hw_ai_probe import inventory as _inv
    return _inv.levantar()


def ler(dxgi=None, sistema=None, dxcore=None, inventory=None, leituras=None, contadores=None, cpu=None, pcie=None, ler_sys=None, avisar=None):
    sistema = sistema or platform.system()
    from hw_ai_probe import gpu_usage
    m = _memoria(); total, livre = m.get('memory_mb'), m.get('memory_available_mb')
    usado = total - livre if total is not None and livre is not None else None
    out = [{'device': 'memory', 'name': 'system memory', 'utilization_pct': round(usado / total * 100, 1) if usado is not None and total else None,
            'memory_used_mb': usado, 'shared_memory_used_mb': None, 'memory_mb': total, **SEM_TEMPO}]
    lts = (leituras or gpu_usage.ler_dispositivos)()
    if sistema != 'Windows':
        c = (cpu or (cpu_linux if sistema == 'Linux' else (lambda: {})))()
        return out + [_linha_cpu(c)] + _pelos_plugins((inventory or _inventario_do_processo)(), lts, ler_sys)
    amostras = (contadores or contadores_pdh)() or []
    if not amostras and avisar:                                     # sem contadores (sandbox, serviço desligado), o uso sai null
        avisar({'source': 'pdh', 'problem': 'the performance counters gave no data: utilization of CPU, GPU and NPU is unknown (null)',
                'hint': 'run outside a sandbox, or check that the Performance Counters service is enabled (lodctr /r as administrator)'})
    try: adaptadores_dxgi = (dxgi or _dxgi.listar)()
    except Exception: adaptadores_dxgi = []                     # noqa: BLE001
    try: core = (dxcore or _dxcore.listar)()
    except Exception: core = []                                 # noqa: BLE001
    from hw_ai_probe.inventory import windows as _win
    try: links = (pcie or _win.links_pcie)() or {}
    except Exception: links = {}                                # noqa: BLE001 — sem o link, os outros números valem
    linhas = _com_link(dispositivos(adaptadores(amostras), adaptadores_dxgi, core), adaptadores_dxgi, links)
    return out + [_linha_cpu(cpu_windows(amostras))] + _com_temperatura(linhas, lts)
