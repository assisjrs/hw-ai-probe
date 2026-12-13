"""Os adaptadores pelo DXCore do Windows, por ctypes, sem dependência. O que só ele diz:
  · se o adaptador é INTEGRADO (o sinal do próprio sistema; a régua 'pouca memória dedicada' erra em APU com memória reservada);
  · os aceleradores só de computação (o NPU), que o DXGI não lista, com o nome e o LUID (o mesmo dos contadores de desempenho).
  listar() → [{'luid', 'name', 'integrated' (None se o driver não diz), 'hardware'}] (fora do Windows, sem DXCore ou se falhar: [])
A lista é a dos adaptadores de aprendizado de máquina genérico (inclui GPUs e NPUs); sem ela, a de computação."""
import ctypes, os


class _GUID(ctypes.Structure):
    _fields_ = [('a', ctypes.c_uint32), ('b', ctypes.c_uint16), ('c', ctypes.c_uint16), ('d', ctypes.c_ubyte * 8)]


def _guid(texto):
    p = texto.strip('{}').split('-')
    return _GUID(int(p[0], 16), int(p[1], 16), int(p[2], 16), (ctypes.c_ubyte * 8)(*bytes.fromhex(p[3] + p[4])))


IID_FABRICA = _guid('{78ee5945-c36e-4b13-a669-005dd11c0f06}')            # IDXCoreAdapterFactory
IID_LISTA = _guid('{526c7776-40e9-459b-b711-f32ad76dfc28}')              # IDXCoreAdapterList
IID_ADAPTADOR = _guid('{f0db4c7f-fe5a-42a2-bd62-f2a6cf6fc83e}')          # IDXCoreAdapter
ATRIBUTOS = (_guid('{b71b0d41-1088-422f-a27c-0250b7d3a988}'),            # D3D12_GENERIC_ML: GPUs e NPUs
             _guid('{248e2800-a793-4724-abaa-23a6de1be090}'))            # D3D12_CORE_COMPUTE: sem a de ML, as de computação
# as posições na tabela de métodos (vtable)
RELEASE, FABRICA_CRIAR_LISTA, LISTA_ADAPTADOR, LISTA_QUANTOS = 2, 3, 3, 4
ADAPTADOR_PROPRIEDADE, ADAPTADOR_TAMANHO = 6, 7
# as propriedades (DXCoreAdapterProperty)
LUID, DESCRICAO, E_HARDWARE, E_INTEGRADO = 0, 2, 11, 12


def _metodo(obj, indice, restype, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[indice])


def _adaptador(a):
    get = _metodo(a, ADAPTADOR_PROPRIEDADE, ctypes.c_long, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p)
    tam = _metodo(a, ADAPTADOR_TAMANHO, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t))
    luid = (ctypes.c_uint32 * 2)()
    if get(a, LUID, 8, luid) != 0: return None
    n = ctypes.c_size_t(); nome = None
    if tam(a, DESCRICAO, ctypes.byref(n)) == 0 and n.value:
        buf = ctypes.create_string_buffer(n.value)
        if get(a, DESCRICAO, n.value, buf) == 0: nome = buf.value.decode('utf-8', 'replace').strip() or None
    integrado, hardware = ctypes.c_bool(), ctypes.c_bool()
    return {'luid': f'0x{luid[1]:08x}_0x{luid[0]:08x}', 'name': nome,
            'integrated': integrado.value if get(a, E_INTEGRADO, 1, ctypes.byref(integrado)) == 0 else None,
            'hardware': hardware.value if get(a, E_HARDWARE, 1, ctypes.byref(hardware)) == 0 else None}


def listar():
    if os.name != 'nt': return []
    try: dx = ctypes.WinDLL('dxcore')
    except OSError: return []                                       # Windows antigo: sem DXCore
    fabrica = ctypes.c_void_p()
    dx.DXCoreCreateAdapterFactory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]   # a assinatura
    dx.DXCoreCreateAdapterFactory.restype = ctypes.c_long                                            # HRESULT
    try:
        if dx.DXCoreCreateAdapterFactory(ctypes.byref(IID_FABRICA), ctypes.byref(fabrica)) != 0 or not fabrica.value: return []
    except (OSError, AttributeError): return []
    try:
        for atributo in ATRIBUTOS:
            lista = ctypes.c_void_p()
            criar = _metodo(fabrica, FABRICA_CRIAR_LISTA, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID),
                            ctypes.POINTER(ctypes.c_void_p))
            if criar(fabrica, 1, ctypes.byref(atributo), ctypes.byref(IID_LISTA), ctypes.byref(lista)) != 0 or not lista.value: continue
            try:
                out, pegar = [], _metodo(lista, LISTA_ADAPTADOR, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
                for i in range(_metodo(lista, LISTA_QUANTOS, ctypes.c_uint32)(lista)):
                    a = ctypes.c_void_p()
                    if pegar(lista, i, ctypes.byref(IID_ADAPTADOR), ctypes.byref(a)) != 0 or not a.value: continue
                    try:
                        x = _adaptador(a)
                        if x: out.append(x)
                    finally: _metodo(a, RELEASE, ctypes.c_ulong)(a)
            finally: _metodo(lista, RELEASE, ctypes.c_ulong)(lista)
            if out: return out
    except OSError: return []
    finally: _metodo(fabrica, RELEASE, ctypes.c_ulong)(fabrica)
    return []
