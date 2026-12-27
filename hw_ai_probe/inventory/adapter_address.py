"""The PCI address of a Windows video adapter, from its LUID, through the graphics kernel (gdi32, D3DKMT), with no dependency.
DXGI and the performance counters know an adapter by its LUID, the tools of the cards by the PCI address: this links the two, and it is
what tells two identical cards apart (ADR-0041).
  pci_slot(luid) → '0000:bb:dd.f', written like raw.pci_slot of the inventory, or None (off Windows, not on PCI, or on failure)"""
import ctypes, os

QUERY_ADDRESS = 6                       # KMTQAITYPE_ADAPTERADDRESS
BUS_BITS = 8                            # Windows puts the PCI segment (domain) above the 8 bits of the bus
MAX_DOMAIN, MAX_DEVICE, MAX_FUNCTION = 0xFFFF, 31, 7   # past these it is not a PCI address (an adapter that is not on PCI gives all bits set)


class _Open(ctypes.Structure):
    """D3DKMT_OPENADAPTERFROMLUID"""
    _fields_ = [('luid_low', ctypes.c_uint32), ('luid_high', ctypes.c_int32), ('handle', ctypes.c_uint32)]


class _Query(ctypes.Structure):
    """D3DKMT_QUERYADAPTERINFO"""
    _fields_ = [('handle', ctypes.c_uint32), ('type', ctypes.c_int32), ('data', ctypes.c_void_p), ('size', ctypes.c_uint32)]


class _Address(ctypes.Structure):
    """D3DKMT_ADAPTERADDRESS"""
    _fields_ = [('bus', ctypes.c_uint32), ('device', ctypes.c_uint32), ('function', ctypes.c_uint32)]


def _gdi32():
    """gdi32.dll with the signature of the three functions; None off Windows, or before Windows 8 (it has no such functions)"""
    if os.name != 'nt': return None
    try:
        lib = ctypes.WinDLL('gdi32')
        for name, arg in (('D3DKMTOpenAdapterFromLuid', _Open), ('D3DKMTQueryAdapterInfo', _Query), ('D3DKMTCloseAdapter', ctypes.c_uint32)):
            f = getattr(lib, name); f.argtypes = [ctypes.POINTER(arg)]; f.restype = ctypes.c_int32
    except (AttributeError, OSError): return None
    return lib


def pci_slot(luid, gdi32=None):
    """luid: '0x<high>_0x<low>', as in DXGI; gdi32: the library (None = the one of the system)"""
    gdi32 = gdi32 or _gdi32()
    if not gdi32 or not luid: return None
    try:
        high, low = (int(x, 16) for x in luid.split('_'))
        opened = _Open(luid_low=low, luid_high=high)
        if gdi32.D3DKMTOpenAdapterFromLuid(ctypes.byref(opened)) != 0: return None
        address = _Address()
        query = _Query(opened.handle, QUERY_ADDRESS, ctypes.cast(ctypes.pointer(address), ctypes.c_void_p), ctypes.sizeof(address))
        try: failed = gdi32.D3DKMTQueryAdapterInfo(ctypes.byref(query)) != 0
        finally: gdi32.D3DKMTCloseAdapter(ctypes.byref(ctypes.c_uint32(opened.handle)))
    except (AttributeError, OSError, ValueError): return None
    domain, bus = address.bus >> BUS_BITS, address.bus & (1 << BUS_BITS) - 1
    if failed or domain > MAX_DOMAIN or address.device > MAX_DEVICE or address.function > MAX_FUNCTION: return None
    return f'{domain:04x}:{bus:02x}:{address.device:02x}.{address.function}'
