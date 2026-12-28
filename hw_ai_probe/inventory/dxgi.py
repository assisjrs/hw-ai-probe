"""The video adapters through the Windows DXGI, via ctypes, with no dependency. Two things only it reports correctly:
  · the ORDER of the adapters: it is the DirectML numbering (the ONNX Runtime device_id) — the directml plugin ties each index to its GPU;
  · the DEDICATED and the SHARED memory of each one: an integrated GPU has little dedicated and a lot of shared memory (without this, the
    18 GB shared by an iGPU could rank ahead of the VRAM of a dedicated GPU).
  list_all() → [{'index', 'name', 'vendor_id', 'device_id', 'dedicated_mb', 'shared_mb', 'software', 'luid', 'pci_slot' (None if unknown)}] (off Windows or on failure: [])
The NPU does not show up here: DXGI only lists graphics adapters (compute-only accelerators are in DXCore)."""
import ctypes, os

from hw_ai_probe.inventory import adapter_address

MB = 1048576
FLAG_SOFTWARE = 2                       # DXGI_ADAPTER_FLAG_SOFTWARE: the Microsoft Basic Render Driver
DXGI_ERROR_NOT_FOUND = 0x887A0002
# the positions in the method table (vtable) of the COM interfaces
RELEASE = 2
FACTORY1_ENUM_ADAPTERS1 = 12            # IUnknown (3) + IDXGIObject (4) + IDXGIFactory (5) → EnumAdapters1
ADAPTER1_GET_DESC1 = 10                 # IUnknown (3) + IDXGIObject (4) + IDXGIAdapter (3) → GetDesc1
ADAPTERS_MAX = 16


class _GUID(ctypes.Structure):
    _fields_ = [('a', ctypes.c_uint32), ('b', ctypes.c_uint16), ('c', ctypes.c_uint16), ('d', ctypes.c_ubyte * 8)]


class _LUID(ctypes.Structure):
    _fields_ = [('low', ctypes.c_uint32), ('high', ctypes.c_int32)]


class _DESC1(ctypes.Structure):
    _fields_ = [('Description', ctypes.c_wchar * 128), ('VendorId', ctypes.c_uint), ('DeviceId', ctypes.c_uint), ('SubSysId', ctypes.c_uint),
                ('Revision', ctypes.c_uint), ('DedicatedVideoMemory', ctypes.c_size_t), ('DedicatedSystemMemory', ctypes.c_size_t),
                ('SharedSystemMemory', ctypes.c_size_t), ('AdapterLuid', _LUID), ('Flags', ctypes.c_uint)]


IID_IDXGIFactory1 = _GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))


def _method(obj, index, restype, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[index])


def list_all():
    if os.name != 'nt': return []
    try: dxgi = ctypes.WinDLL('dxgi')
    except OSError: return []
    factory = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(factory)) != 0 or not factory.value: return []
    out = []
    try:
        enum = _method(factory, FACTORY1_ENUM_ADAPTERS1, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        for i in range(ADAPTERS_MAX):
            adapter = ctypes.c_void_p()
            if enum(factory, i, ctypes.byref(adapter)) != 0 or not adapter.value: break
            try:
                d = _DESC1()
                if _method(adapter, ADAPTER1_GET_DESC1, ctypes.c_long, ctypes.POINTER(_DESC1))(adapter, ctypes.byref(d)) == 0:
                    luid = f'0x{d.AdapterLuid.high & 0xffffffff:08x}_0x{d.AdapterLuid.low:08x}'                    # as in the performance counters
                    out.append({'index': i, 'name': d.Description.strip(), 'vendor_id': f'{d.VendorId:04x}', 'device_id': f'{d.DeviceId:04x}',
                                'dedicated_mb': round(d.DedicatedVideoMemory / MB), 'shared_mb': round(d.SharedSystemMemory / MB),
                                'software': bool(d.Flags & FLAG_SOFTWARE),
                                'luid': luid, 'pci_slot': adapter_address.pci_slot(luid)})
            finally: _method(adapter, RELEASE, ctypes.c_ulong)(adapter)
    except OSError: return []
    finally: _method(factory, RELEASE, ctypes.c_ulong)(factory)
    return out
