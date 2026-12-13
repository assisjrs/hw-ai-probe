"""A fonte de energia agora: tomada ('ac'), bateria ('battery') ou desconhecida (None). Num notebook na bateria as medidas caem
30–60%: quem compara resultados precisa saber (ADR-0006). Só leitura, só biblioteca padrão."""
import ctypes, glob, os

FONTES_EXTERNAS = ('Mains', 'USB', 'USB_C', 'USB_PD', 'USB_PD_DRP', 'USB_PD_PPS', 'USB_DCP', 'USB_CDP', 'USB_ACA', 'Wireless')   # os tipos de fonte que não são bateria


def de_status_windows(ac_line):
    """o ACLineStatus do GetSystemPowerStatus: 1 tomada, 0 bateria, 255 desconhecido"""
    return {1: 'ac', 0: 'battery'}.get(ac_line)


def windows():
    class Estado(ctypes.Structure):
        _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte), ('BatteryLifePercent', ctypes.c_ubyte),
                    ('SystemStatusFlag', ctypes.c_ubyte), ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]
    try:
        k32 = ctypes.WinDLL('kernel32'); e = Estado()
        k32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(Estado)]; k32.GetSystemPowerStatus.restype = ctypes.c_int
        return de_status_windows(e.ACLineStatus) if k32.GetSystemPowerStatus(ctypes.byref(e)) else None
    except (AttributeError, OSError): return None


def _ler(pasta, nome):
    """o texto do arquivo `nome` da entrada de power_supply, ou None se não existe"""
    try:
        with open(os.path.join(pasta, nome), encoding='utf-8') as f: return f.read().strip()
    except OSError: return None


def linux(raiz='/'):
    """pelas fontes externas em /sys/class/power_supply (Mains, USB-C e afins, sem a bateria): alguma ligada → tomada; todas
    desligadas → bateria, se a máquina tem bateria própria, senão tomada (um desktop roda na rede elétrica); nenhuma fonte → None.
    Entradas com scope 'Device' (mouse, base, controle) são de periféricos e não entram na conta"""
    estados = []; tem_bateria = False
    for pasta in glob.glob(os.path.join(raiz, 'sys', 'class', 'power_supply', '*')):
        if _ler(pasta, 'scope') == 'Device': continue
        tipo = _ler(pasta, 'type')
        if tipo == 'Battery': tem_bateria = True
        elif tipo in FONTES_EXTERNAS and _ler(pasta, 'online') is not None: estados.append(_ler(pasta, 'online') == '1')
    if not estados: return None
    return 'ac' if any(estados) or not tem_bateria else 'battery'


def fonte():
    if os.name == 'nt': return windows()
    if os.path.isdir('/sys/class/power_supply'): return linux()
    return None
