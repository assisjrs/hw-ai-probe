"""Windows: uma chamada de PowerShell com Get-CimInstance, saída em JSON; cada seção tolera falha. Limites sem dependência:
a memória da GPU vem do registro (HardwareInformation.qwMemorySize; o AdapterRAM do CIM trava em 4 GB e é ignorado quando está no teto);
aceleradores de IA (NPU) só aparecem se o driver os registra nas classes ComputeAccelerator/NeuralProcessor; instruções, ver instructions.py.
O que está nessas classes o sistema já diz que é acelerador (identificado, qualquer nome: uma NPU saía 'known: false');
a versão do driver vem do registro e o modelo dos ids PCI, sem precisar de backend."""
import ctypes, json, os, re

from hw_ai_probe.inventory import instructions
from hw_ai_probe.inventory.common import cpu_basica, dispositivo, nomes_casam

MB = 1048576
TETO_ADAPTER_RAM = 4294967295                  # o campo é de 32 bits: nesse valor ou acima não diz a memória de verdade
INTEGRADA_MB = 512                             # GPU com menos memória dedicada que isso (e memória compartilhada) é integrada
CLASSE_GPU = '{4d36e968-e325-11ce-bfc1-08002be10318}'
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
$r | ConvertTo-Json -Depth 4 -Compress""" % CLASSE_GPU)
TIPOS_MEMORIA = {20: 'DDR', 21: 'DDR2', 24: 'DDR3', 26: 'DDR4', 27: 'LPDDR', 28: 'LPDDR2', 29: 'LPDDR3', 30: 'LPDDR4', 34: 'DDR5', 35: 'LPDDR5'}
BARRAMENTOS = {1: 'scsi', 2: 'atapi', 3: 'ata', 7: 'usb', 8: 'raid', 10: 'sas', 11: 'sata', 12: 'sd', 13: 'mmc', 17: 'nvme'}
MIDIA = {3: 'hdd', 4: 'ssd'}


def _lista(x):
    return [] if x is None else [x] if isinstance(x, dict) else list(x)


def _texto(x): return (x or '').strip() or None


def _mb_de_bytes(v):
    if isinstance(v, list) and v and all(isinstance(b, int) for b in v): v = int.from_bytes(bytes(b % 256 for b in v), 'little')   # REG_BINARY
    if isinstance(v, bool) or not isinstance(v, (int, float)): return None
    return round(v / MB)


CHAVE_CPU = r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'


CHAVE_ENUM, CHAVE_CLASSE = r'SYSTEM\CurrentControlSet\Enum', r'SYSTEM\CurrentControlSet\Control\Class'


def nucleos_fisicos():
    """os núcleos físicos pela API (GetLogicalProcessorInformation: uma entrada RelationProcessorCore por núcleo), ou None"""
    info = _info_processador()
    return sum(1 for x in info if x.relacao == 0) or None if info is not None else None


def nucleos_por_eficiencia():
    """{classe de eficiência: núcleos} pela GetLogicalProcessorInformationEx (RelationProcessorCore = 0; o byte
    EfficiencyClass de cada registro: a classe maior é a de desempenho); None sem a API"""
    try:
        k32 = ctypes.WinDLL('kernel32')
        f = k32.GetLogicalProcessorInformationEx
        f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]; f.restype = ctypes.c_int
        tam = ctypes.c_ulong(0); f(0, None, ctypes.byref(tam))
        if not tam.value: return None
        buf = ctypes.create_string_buffer(tam.value)
        if not f(0, buf, ctypes.byref(tam)): return None
    except (AttributeError, OSError, ValueError): return None
    dados, out, pos = buf.raw[:tam.value], {}, 0
    while pos + 10 <= len(dados):
        relacao, tamanho = int.from_bytes(dados[pos:pos + 4], 'little'), int.from_bytes(dados[pos + 4:pos + 8], 'little')
        if not tamanho: break
        if relacao == 0: out[dados[pos + 9]] = out.get(dados[pos + 9], 0) + 1   # Flags em +8, EfficiencyClass em +9
        pos += tamanho
    return out or None


def cache_maior_mb():
    """o maior cache do processador (o L3, em geral), em MB, pela mesma API (RelationCache = 2; Size são os bytes 4 a 8 do
    CACHE_DESCRIPTOR na união), ou None"""
    info = _info_processador()
    tamanhos = [int.from_bytes(bytes(x.uniao)[4:8], 'little') for x in info or [] if x.relacao == 2]
    return round(max(tamanhos) / 2 ** 20, 1) if tamanhos and max(tamanhos) else None


class InfoProcessador(ctypes.Structure):
    """SYSTEM_LOGICAL_PROCESSOR_INFORMATION. A união começa alinhada a 8 (ULONGLONG Reserved[2]); com c_ubyte*16 ela ficava 4 bytes
    antes e o tamanho do cache saía errado (4 MB no lugar de 24)"""
    _fields_ = [('mascara', ctypes.c_size_t), ('relacao', ctypes.c_int), ('uniao', ctypes.c_ulonglong * 2)]


def _info_processador():
    """as entradas de GetLogicalProcessorInformation, ou None"""
    _Info = InfoProcessador
    tam = ctypes.c_ulong(0)
    try:
        k32 = ctypes.WinDLL('kernel32')                                       # a assinatura (32 e 64 bits)
        k32.GetLogicalProcessorInformation.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k32.GetLogicalProcessorInformation.restype = ctypes.c_int
        k32.GetLogicalProcessorInformation(None, ctypes.byref(tam))
        buf = (_Info * (tam.value // ctypes.sizeof(_Info)))()
        if not k32.GetLogicalProcessorInformation(buf, ctypes.byref(tam)): return None
    except (AttributeError, OSError, ValueError): return None
    return list(buf)


def _hibrida(classes):
    """numa CPU híbrida (mais de uma classe de eficiência), os núcleos de desempenho (a classe maior) e os eficientes (o resto)"""
    if not classes or len(classes) < 2: return {}
    maior = max(classes)
    return {'performance_core_count': classes[maior], 'efficient_core_count': sum(n for c, n in classes.items() if c != maior)}


def _cpu(ctx):
    """a CPU pelo registro (o sistema diz: identificada), os núcleos pela API e as instruções pelo cpuid — o CIM do
    processador levava 1,3 s; sem o registro (raro), o básico da biblioteca padrão, com as instruções"""
    inst = (ctx.instrucoes_windows or instructions.do_windows)()
    nome = ctx.registro(CHAVE_CPU, 'ProcessorNameString')
    if not nome:
        basica = cpu_basica(ctx); basica.update(instructions=list(inst), precisions=instructions.precisoes_cpu(inst))
        return basica
    return dispositivo('cpu', name=str(nome).strip(), vendor=_texto(ctx.registro(CHAVE_CPU, 'VendorIdentifier')),
                       model=_texto(ctx.registro(CHAVE_CPU, 'Identifier')), instructions=list(inst), precisions=instructions.precisoes_cpu(inst),
                       raw={'core_count': ctx.nucleos(), 'thread_count': os.cpu_count(), 'base_clock_mhz': ctx.registro(CHAVE_CPU, '~MHz'),
                            'cache_mb': ctx.cache_mb(), **_hibrida(ctx.classes_de_nucleo())})


CHAVE_PCIE = '3ab22e31-8264-4b4e-9af5-a8d2d8e33e62'          # DEVPKEY_PciDevice_*: 9 a 12 = link atual e máximo (velocidade, pistas)
DEVPROP_UINT32 = 7                                        # o tipo das quatro propriedades do link (conferido antes de ler)
PROPRIEDADES_PCIE = (('generation', 9), ('lane_count', 10), ('max_generation', 11), ('max_lane_count', 12))


def links_pcie():
    """{id PnP em maiúsculas: {generation, lane_count, max_generation, max_lane_count}} de cada dispositivo PCI que tem link PCIe
    (a integrada e a NPU dentro do processador não têm), pelo gerenciador de dispositivos (cfgmgr32: vale para qualquer fabricante)"""
    import ctypes, uuid
    from ctypes import wintypes
    try: cfg = ctypes.WinDLL('cfgmgr32')
    except (AttributeError, OSError): return {}
    class _Chave(ctypes.Structure): _fields_ = [('fmtid', ctypes.c_byte * 16), ('pid', wintypes.ULONG)]
    U, PU = wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)                      # as assinaturas (32 e 64 bits)
    cfg.CM_Get_Device_ID_List_SizeW.argtypes = [PU, wintypes.LPCWSTR, U]
    cfg.CM_Get_Device_ID_ListW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_wchar), U, U]
    cfg.CM_Locate_DevNodeW.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.LPCWSTR, U]
    cfg.CM_Get_DevNode_PropertyW.argtypes = [wintypes.DWORD, ctypes.POINTER(_Chave), PU, ctypes.c_void_p, PU, U]
    for f in (cfg.CM_Get_Device_ID_List_SizeW, cfg.CM_Get_Device_ID_ListW, cfg.CM_Locate_DevNodeW, cfg.CM_Get_DevNode_PropertyW): f.restype = U
    tam = wintypes.ULONG()
    if cfg.CM_Get_Device_ID_List_SizeW(ctypes.byref(tam), 'PCI', 1) != 0 or not tam.value: return {}    # 1: CM_GETIDLIST_FILTER_ENUMERATOR
    buf = ctypes.create_unicode_buffer(tam.value)
    if cfg.CM_Get_Device_ID_ListW('PCI', buf, tam.value, 1) != 0: return {}
    out = {}
    for pnp in (x for x in buf[:tam.value].split('\x00') if x):
        no = wintypes.DWORD()
        if cfg.CM_Locate_DevNodeW(ctypes.byref(no), pnp, 0) != 0: continue
        link = {}
        for nome, pid in PROPRIEDADES_PCIE:
            k = _Chave(); ctypes.memmove(k.fmtid, uuid.UUID(CHAVE_PCIE).bytes_le, 16); k.pid = pid
            tipo, valor, t = wintypes.ULONG(), wintypes.ULONG(), wintypes.ULONG(ctypes.sizeof(wintypes.ULONG))
            if (cfg.CM_Get_DevNode_PropertyW(no, ctypes.byref(k), ctypes.byref(tipo), ctypes.cast(ctypes.pointer(valor), ctypes.c_void_p),
                                             ctypes.byref(t), 0) == 0 and tipo.value == DEVPROP_UINT32):
                link[nome] = valor.value or None
        if any(link.values()): out[pnp.upper()] = {nome: link.get(nome) for nome, _ in PROPRIEDADES_PCIE}
    return out


LOCALIZACAO_PCI = re.compile(r'PCI bus (\d+), device (\d+), function (\d+)|;\((\d+),(\d+),(\d+)\)\s*$', re.I)   # o texto ou o recurso


def _pci_slot(ctx, pnp):
    """o endereço PCI (0000:bb:dd.f) pelo LocationInformation do registro; desempata os ids de placas iguais"""
    m = LOCALIZACAO_PCI.search(str(ctx.registro(f'{CHAVE_ENUM}\\{pnp}', 'LocationInformation') or '')) if pnp else None
    if not m: return None
    b, d, f = (int(x) for x in (m.groups()[:3] if m.group(1) else m.groups()[3:]))
    return f'0000:{b:02x}:{d:02x}.{f}'


def _com_link(d, links):
    l = links.get(str(d['raw'].get('pnp_device_id') or '').upper()) or {}
    d.update(max_pcie_generation=l.get('max_generation'), max_pcie_lane_count=l.get('max_lane_count'))


def _driver(ctx, pnp):
    """a versão e o fabricante do driver de um dispositivo pelo registro (Enum\\<id>\\Driver → Class\\<driver>); a lista de
    drivers assinados do CIM levava 2,7 s"""
    chave = ctx.registro(f'{CHAVE_ENUM}\\{pnp}', 'Driver') if pnp else None
    if not chave: return {}
    return {'versao': _texto(ctx.registro(f'{CHAVE_CLASSE}\\{chave}', 'DriverVersion')),
            'fabricante': _texto(ctx.registro(f'{CHAVE_CLASSE}\\{chave}', 'ProviderName'))}


def _gpus(dados):
    memorias = [(_texto(m.get('name')), m.get('mem')) for m in _lista(dados.get('gpu_mem'))]
    out = []
    for g in _lista(dados.get('gpu')):
        nome = _texto(g.get('Name'))
        mem = next((_mb_de_bytes(m) for n, m in memorias if n and nome and (n.lower() == nome.lower() or nomes_casam(n, nome)) and _mb_de_bytes(m)), None)
        ram = g.get('AdapterRAM')
        if mem is None and isinstance(ram, int) and 0 < ram < TETO_ADAPTER_RAM: mem = _mb_de_bytes(ram)
        out.append(dispositivo('gpu', name=nome, vendor=_texto(g.get('AdapterCompatibility')), driver_version=_texto(g.get('DriverVersion')),
                               memory_mb=mem, model=_modelo_pci(g.get('PNPDeviceID')),
                               raw={'pnp_device_id': g.get('PNPDeviceID')}))
    return out


def _modelo_pci(pnp):
    ids = re.search(r'VEN_([0-9A-Fa-f]{4})&DEV_([0-9A-Fa-f]{4})', pnp or '')
    return f'pci:{ids.group(1).lower()}:{ids.group(2).lower()}' if ids else None


def integrada(adaptador_dxgi, por_luid):
    """o sinal do sistema (DXCore: IsIntegrated); sem ele, a régua: pouca memória dedicada e alguma compartilhada"""
    sinal = (por_luid.get((adaptador_dxgi.get('luid') or '').lower()) or {}).get('integrated')
    if sinal is not None: return sinal
    return (adaptador_dxgi.get('dedicated_mb') or 0) < INTEGRADA_MB and (adaptador_dxgi.get('shared_mb') or 0) > 0


def _com_dxgi(gpus, adaptadores, dxcore=()):
    """o DXGI diz a memória dedicada e a compartilhada de cada GPU e a ordem dele (a do DirectML: raw.dxgi_index); o DXCore diz
    se é integrada (a integrada sai compartilhada mesmo sem plugin). Casa pelos ids PCI, depois pelo nome; um adaptador por GPU"""
    por_luid = {(x.get('luid') or '').lower(): x for x in dxcore or []}; usados = set()
    for g in gpus:
        livres = [x for x in adaptadores if not x.get('software') and x['index'] not in usados]
        a = next((x for x in livres if g['model'] == f'pci:{x.get("vendor_id")}:{x.get("device_id")}'), None) or \
            next((x for x in livres if nomes_casam(x.get('name'), g['name'])), None)
        if a is None: continue
        usados.add(a['index']); g['raw']['dxgi_index'] = a['index']
        if integrada(a, por_luid): g['shared_memory'] = True
        elif g['memory_mb'] is None and a.get('dedicated_mb'): g['memory_mb'] = a['dedicated_mb']
    return gpus


def _gpus_do_dxgi(adaptadores):
    """sem o CIM, as GPUs vêm do DXGI (nome, ids PCI, memória dedicada); o software (Basic Render) fica fora"""
    return [dispositivo('gpu', name=_texto(a.get('name')), model=f'pci:{a.get("vendor_id")}:{a.get("device_id")}' if a.get('vendor_id') else None,
                        raw={'source': 'dxgi'}) for a in adaptadores if not a.get('software')]


def _npus_do_dxcore(dxcore, adaptadores, ja):
    """um adaptador de hardware que o DXCore lista (ML) e o DXGI não (o DXGI só lista placas de vídeo) é um acelerador; entra
    como NPU se ninguém mais o listou (o nome do CIM e o do DXCore podem diferir: 'Fake(R) AI Boost' × 'Fake AI Boost').
    O CIM pode dar um nome genérico ('NPU Compute Accelerator Device') que não casa com nenhum; cada acelerador do CIM sem par
    pelo nome fica com um adaptador do DXCore sem par, na ordem (são a mesma placa vista por duas fontes)"""
    graficos = {(a.get('luid') or '').lower() for a in adaptadores}
    soltos = [x for x in dxcore if x.get('hardware') and (x.get('luid') or '').lower() not in graficos
              and not any(nomes_casam(x.get('name'), d.get('name')) for d in ja)]
    sem_par = [d for d in ja if d['type'] == 'npu' and not any(nomes_casam(x.get('name'), d.get('name')) for x in dxcore)]
    return [dispositivo('npu', name=_texto(x.get('name')), raw={'luid': x.get('luid'), 'source': 'dxcore'}) for x in soltos[len(sem_par):]]


def _aceleradores(ctx, dados):
    out = []
    for a in _lista(dados.get('accel')):
        nome, pnp = _texto(a.get('Name')), a.get('PNPDeviceID') or ''
        drv = _driver(ctx, pnp)
        out.append(dispositivo('npu', name=nome, vendor=_texto(a.get('Manufacturer')) or drv.get('fabricante'),
                               driver_version=drv.get('versao'), model=_modelo_pci(pnp),
                               raw={'name': a.get('Name'), 'manufacturer': a.get('Manufacturer'), 'pnp_class': a.get('PNPClass'),
                                    'pnp_device_id': a.get('PNPDeviceID')}))
    return out


def _memoria(dados):
    mods = [{'memory_mb': _mb_de_bytes(m.get('Capacity')), 'speed_mhz': m.get('Speed') or m.get('ConfiguredClockSpeed'),
             'type': TIPOS_MEMORIA.get(m.get('SMBIOSMemoryType'), 'unknown')} for m in _lista(dados.get('mem_modules'))]
    total = _mb_de_bytes(dados.get('mem_total'))
    if total is None and mods and all(m['memory_mb'] for m in mods): total = sum(m['memory_mb'] for m in mods)
    return {'memory_mb': total, 'modules': mods}


def _gb(v): return round(v / 1e9, 1) if isinstance(v, (int, float)) else None


def _discos(dados):
    out = [{'model': _texto(d.get('FriendlyName')), 'size_gb': _gb(d.get('Size')), 'type': MIDIA.get(d.get('MediaType'), 'unknown'),
            'bus': BARRAMENTOS.get(d.get('BusType'), 'unknown')} for d in _lista(dados.get('disks'))]
    if out: return out
    return [{'model': _texto(d.get('Model')), 'size_gb': _gb(d.get('Size')), 'type': 'unknown',
             'bus': (_texto(d.get('InterfaceType')) or 'unknown').lower()} for d in _lista(dados.get('disks_win32'))]


DICA_CIM = ('the system query (PowerShell Get-CimInstance / WMI) gave no data: run outside a sandbox or with access to WMI; '
            'devices, memory and disks may be missing')
SECOES_CIM = (('disks', ('disks', 'disks_win32'), 'no disk listed'),)


DICA_DXGI = 'GPU memory and the DirectML order may be missing'


def _avisar_cim(ctx, dados, adaptadores):
    """o CIM que não responde (ou responde sem uma seção que toda máquina tem) vira aviso, em vez de degradar calado.
    O que outra fonte cobre não avisa (as GPUs pelo DXGI; o tamanho da memória pela API direta, que o _checar confere no fim)"""
    if not dados: ctx.avisar('cim', 'PowerShell Get-CimInstance gave no answer', DICA_CIM); return
    for nome, chaves, problema in SECOES_CIM:
        if not any(_lista(dados.get(k)) for k in chaves): ctx.avisar(f'cim.{nome}', problema, DICA_CIM)
    if not _lista(dados.get('gpu')) and not any(not a.get('software') for a in adaptadores):
        ctx.avisar('cim.gpu', 'no video adapter listed (DXGI lists none either)', DICA_CIM)


def coletar(ctx):
    saida = ctx.roda(['powershell', '-NoProfile', '-Command', SCRIPT], 120)
    try: dados = json.loads(saida) if saida else {}
    except ValueError: dados = {}
    if not isinstance(dados, dict): dados = {}
    try:
        adaptadores = ctx.dxgi() or []
        if not adaptadores: ctx.avisar('dxgi', 'DXGI listed no adapter (every Windows lists at least the software one)', DICA_DXGI)
    except Exception as e:                                              # noqa: BLE001 — sem DXGI, a GPU fica como o sistema disse
        adaptadores = []; ctx.avisar('dxgi', f'DXGI failed: {e}'[:200], DICA_DXGI)
    _avisar_cim(ctx, dados, adaptadores)
    try: dxcore = getattr(ctx, 'dxcore', lambda: [])() or []
    except Exception as e:                                              # noqa: BLE001
        dxcore = []; ctx.avisar('dxcore', f'DXCore failed: {e}'[:200], 'integrated GPUs and NPUs may be missing or misread')
    gpus = _com_dxgi(_gpus(dados) or _gpus_do_dxgi(adaptadores), adaptadores, dxcore)
    try: links = getattr(ctx, 'pcie', lambda: {})() or {}
    except Exception as e:                                              # noqa: BLE001
        links = {}; ctx.avisar('pcie', f'PCIe link query failed: {e}'[:200], 'the PCIe generation and lanes stay unknown')
    for g in gpus:
        slot = _pci_slot(ctx, g['raw'].get('pnp_device_id'))
        if slot: g['raw']['pci_slot'] = slot
        _com_link(g, links)
    acel = _aceleradores(ctx, dados); acel += _npus_do_dxcore(dxcore, adaptadores, gpus + acel)
    for a in acel:
        slot = _pci_slot(ctx, a['raw'].get('pnp_device_id'))
        if slot: a['raw']['pci_slot'] = slot
        _com_link(a, links)
    return {'devices': [_cpu(ctx)] + gpus + acel, 'memory': _memoria(dados), 'disks': _discos(dados),
            'audio': [{'name': _texto(a.get('Name')), 'vendor': _texto(a.get('Manufacturer'))} for a in _lista(dados.get('audio'))]}
