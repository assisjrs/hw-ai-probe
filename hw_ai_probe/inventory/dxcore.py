"""The adapters through Windows DXCore, by ctypes, with no dependency. What only it says:
  · whether the adapter is INTEGRATED (the system's own signal; the 'little dedicated memory' rule gets APUs with reserved memory wrong);
  · the compute-only accelerators (the NPU), which DXGI does not list, with the name, PCI ids, memory and LUID (the same as the performance counters).
  list_all() → [{'luid', 'name', 'vendor_id', 'device_id', 'dedicated_mb', 'shared_mb', 'integrated' (None if the driver does not say), 'hardware'}] (outside Windows, without DXCore or on failure: [])
The list is the one of generic machine learning adapters (it includes GPUs and NPUs); without it, the compute one."""
import ctypes, os

MB = 1048576


class _GUID(ctypes.Structure):
    _fields_ = [('a', ctypes.c_uint32), ('b', ctypes.c_uint16), ('c', ctypes.c_uint16), ('d', ctypes.c_ubyte * 8)]


class _HardwareID(ctypes.Structure):
    _fields_ = [('vendor', ctypes.c_uint32), ('device', ctypes.c_uint32), ('subsys', ctypes.c_uint32), ('rev', ctypes.c_uint32)]


def _guid(text):
    p = text.strip('{}').split('-')
    return _GUID(int(p[0], 16), int(p[1], 16), int(p[2], 16), (ctypes.c_ubyte * 8)(*bytes.fromhex(p[3] + p[4])))


IID_FACTORY = _guid('{78ee5945-c36e-4b13-a669-005dd11c0f06}')            # IDXCoreAdapterFactory
IID_LIST = _guid('{526c7776-40e9-459b-b711-f32ad76dfc28}')              # IDXCoreAdapterList
IID_ADAPTER = _guid('{f0db4c7f-fe5a-42a2-bd62-f2a6cf6fc83e}')          # IDXCoreAdapter
ATTRIBUTES = (_guid('{b71b0d41-1088-422f-a27c-0250b7d3a988}'),            # D3D12_GENERIC_ML: GPUs and NPUs
             _guid('{248e2800-a793-4724-abaa-23a6de1be090}'))            # D3D12_CORE_COMPUTE: without the ML one, the compute ones
# the positions in the method table (vtable)
RELEASE, FACTORY_CREATE_LIST, LIST_GET_ADAPTER, LIST_COUNT = 2, 3, 3, 4
ADAPTER_PROPERTY, ADAPTER_SIZE = 6, 7
# the properties (DXCoreAdapterProperty)
LUID, DESCRIPTION, HARDWARE_ID, DEDICATED_ADAPTER_MEMORY, SHARED_SYSTEM_MEMORY, IS_HARDWARE, IS_INTEGRATED = 0, 2, 3, 7, 9, 11, 12


def _method(obj, index, restype, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[index])


def _adapter(a):
    get = _method(a, ADAPTER_PROPERTY, ctypes.c_long, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p)
    get_size = _method(a, ADAPTER_SIZE, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t))
    luid = (ctypes.c_uint32 * 2)()
    if get(a, LUID, 8, luid) != 0: return None
    n = ctypes.c_size_t(); name = None
    if get_size(a, DESCRIPTION, ctypes.byref(n)) == 0 and n.value:
        buf = ctypes.create_string_buffer(n.value)
        if get(a, DESCRIPTION, n.value, buf) == 0: name = buf.value.decode('utf-8', 'replace').strip() or None
    hwid = _HardwareID()
    has_hwid = get(a, HARDWARE_ID, ctypes.sizeof(hwid), ctypes.byref(hwid)) == 0 and hwid.vendor
    dedicated, shared = ctypes.c_uint64(), ctypes.c_uint64()
    ded_mb = round(dedicated.value / MB) if get(a, DEDICATED_ADAPTER_MEMORY, 8, ctypes.byref(dedicated)) == 0 else None
    sh_mb = round(shared.value / MB) if get(a, SHARED_SYSTEM_MEMORY, 8, ctypes.byref(shared)) == 0 else None
    is_integrated, hardware = ctypes.c_bool(), ctypes.c_bool()
    return {'luid': f'0x{luid[1]:08x}_0x{luid[0]:08x}', 'name': name,
            'vendor_id': f'{hwid.vendor:04x}' if has_hwid else None, 'device_id': f'{hwid.device:04x}' if has_hwid else None,
            'dedicated_mb': ded_mb, 'shared_mb': sh_mb,
            'integrated': is_integrated.value if get(a, IS_INTEGRATED, 1, ctypes.byref(is_integrated)) == 0 else None,
            'hardware': hardware.value if get(a, IS_HARDWARE, 1, ctypes.byref(hardware)) == 0 else None}


def list_all():
    if os.name != 'nt': return []
    try: dx = ctypes.WinDLL('dxcore')
    except OSError: return []                                       # old Windows: no DXCore
    factory = ctypes.c_void_p()
    dx.DXCoreCreateAdapterFactory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]   # the signature
    dx.DXCoreCreateAdapterFactory.restype = ctypes.c_long                                            # HRESULT
    try:
        if dx.DXCoreCreateAdapterFactory(ctypes.byref(IID_FACTORY), ctypes.byref(factory)) != 0 or not factory.value: return []
    except (OSError, AttributeError): return []
    try:
        for attribute in ATTRIBUTES:
            items = ctypes.c_void_p()
            create = _method(factory, FACTORY_CREATE_LIST, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID),
                            ctypes.POINTER(ctypes.c_void_p))
            if create(factory, 1, ctypes.byref(attribute), ctypes.byref(IID_LIST), ctypes.byref(items)) != 0 or not items.value: continue
            try:
                out, get_adapter = [], _method(items, LIST_GET_ADAPTER, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
                for i in range(_method(items, LIST_COUNT, ctypes.c_uint32)(items)):
                    a = ctypes.c_void_p()
                    if get_adapter(items, i, ctypes.byref(IID_ADAPTER), ctypes.byref(a)) != 0 or not a.value: continue
                    try:
                        x = _adapter(a)
                        if x: out.append(x)
                    finally: _method(a, RELEASE, ctypes.c_ulong)(a)
            finally: _method(items, RELEASE, ctypes.c_ulong)(items)
            if out: return out
    except OSError: return []
    finally: _method(factory, RELEASE, ctypes.c_ulong)(factory)
    return []
