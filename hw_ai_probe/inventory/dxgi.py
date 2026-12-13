"""Os adaptadores de vídeo pelo DXGI do Windows, por ctypes, sem dependência. Duas coisas que só ele diz direito:
  · a ORDEM dos adaptadores: é a numeração do DirectML (o device_id do ONNX Runtime) — o plugin directml liga cada índice à sua GPU;
  · a memória DEDICADA e a COMPARTILHADA de cada um: a GPU integrada tem pouca dedicada e muita compartilhada (sem isso, os 18 GB
    compartilhados de uma iGPU podiam passar na frente da VRAM de uma GPU dedicada).
  listar() → [{'index', 'name', 'vendor_id', 'device_id', 'dedicated_mb', 'shared_mb', 'software', 'luid'}] (fora do Windows ou se falhar: [])
O NPU não aparece aqui: o DXGI só lista adaptadores gráficos (os aceleradores só de computação ficam no DXCore)."""
import ctypes, os

MB = 1048576
FLAG_SOFTWARE = 2                       # DXGI_ADAPTER_FLAG_SOFTWARE: o Microsoft Basic Render Driver
DXGI_ERROR_NOT_FOUND = 0x887A0002
# as posições na tabela de métodos (vtable) das interfaces COM
RELEASE = 2
FACTORY1_ENUM_ADAPTERS1 = 12            # IUnknown (3) + IDXGIObject (4) + IDXGIFactory (5) → EnumAdapters1
ADAPTER1_GET_DESC1 = 10                 # IUnknown (3) + IDXGIObject (4) + IDXGIAdapter (3) → GetDesc1
ADAPTERES_MAX = 16


class _GUID(ctypes.Structure):
    _fields_ = [('a', ctypes.c_uint32), ('b', ctypes.c_uint16), ('c', ctypes.c_uint16), ('d', ctypes.c_ubyte * 8)]


class _LUID(ctypes.Structure):
    _fields_ = [('baixo', ctypes.c_uint32), ('alto', ctypes.c_int32)]


class _DESC1(ctypes.Structure):
    _fields_ = [('Description', ctypes.c_wchar * 128), ('VendorId', ctypes.c_uint), ('DeviceId', ctypes.c_uint), ('SubSysId', ctypes.c_uint),
                ('Revision', ctypes.c_uint), ('DedicatedVideoMemory', ctypes.c_size_t), ('DedicatedSystemMemory', ctypes.c_size_t),
                ('SharedSystemMemory', ctypes.c_size_t), ('AdapterLuid', _LUID), ('Flags', ctypes.c_uint)]


IID_IDXGIFactory1 = _GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))


def _metodo(obj, indice, restype, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[indice])


def listar():
    if os.name != 'nt': return []
    try: dxgi = ctypes.WinDLL('dxgi')
    except OSError: return []
    fabrica = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(fabrica)) != 0 or not fabrica.value: return []
    out = []
    try:
        enum = _metodo(fabrica, FACTORY1_ENUM_ADAPTERS1, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        for i in range(ADAPTERES_MAX):
            adaptador = ctypes.c_void_p()
            if enum(fabrica, i, ctypes.byref(adaptador)) != 0 or not adaptador.value: break
            try:
                d = _DESC1()
                if _metodo(adaptador, ADAPTER1_GET_DESC1, ctypes.c_long, ctypes.POINTER(_DESC1))(adaptador, ctypes.byref(d)) == 0:
                    out.append({'index': i, 'name': d.Description.strip(), 'vendor_id': f'{d.VendorId:04x}', 'device_id': f'{d.DeviceId:04x}',
                                'dedicated_mb': round(d.DedicatedVideoMemory / MB), 'shared_mb': round(d.SharedSystemMemory / MB),
                                'software': bool(d.Flags & FLAG_SOFTWARE),
                                'luid': f'0x{d.AdapterLuid.alto & 0xffffffff:08x}_0x{d.AdapterLuid.baixo:08x}'})   # como nos contadores de desempenho
            finally: _metodo(adaptador, RELEASE, ctypes.c_ulong)(adaptador)
    except OSError: return []
    finally: _metodo(fabrica, RELEASE, ctypes.c_ulong)(fabrica)
    return out
