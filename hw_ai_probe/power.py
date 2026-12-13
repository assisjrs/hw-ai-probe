"""The current power source: wall outlet ('ac'), battery ('battery') or unknown (None). On a laptop running on battery the measurements
drop 30-60%: anyone comparing results needs to know (ADR-0006). Read-only, standard library only."""
import ctypes, glob, os

EXTERNAL_SOURCES = ('Mains', 'USB', 'USB_C', 'USB_PD', 'USB_PD_DRP', 'USB_PD_PPS', 'USB_DCP', 'USB_CDP', 'USB_ACA', 'Wireless')   # the source types that are not a battery


def from_windows_status(ac_line):
    """the ACLineStatus of GetSystemPowerStatus: 1 outlet, 0 battery, 255 unknown"""
    return {1: 'ac', 0: 'battery'}.get(ac_line)


def windows():
    class State(ctypes.Structure):
        _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte), ('BatteryLifePercent', ctypes.c_ubyte),
                    ('SystemStatusFlag', ctypes.c_ubyte), ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]
    try:
        k32 = ctypes.WinDLL('kernel32'); e = State()
        k32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(State)]; k32.GetSystemPowerStatus.restype = ctypes.c_int
        return from_windows_status(e.ACLineStatus) if k32.GetSystemPowerStatus(ctypes.byref(e)) else None
    except (AttributeError, OSError): return None


def _read(folder, name):
    """the text of file `name` in a power_supply entry, or None if it does not exist"""
    try:
        with open(os.path.join(folder, name), encoding='utf-8') as f: return f.read().strip()
    except OSError: return None


def linux(root='/'):
    """from the external sources in /sys/class/power_supply (Mains, USB-C and the like, not the battery): any plugged in -> outlet;
    all unplugged -> battery, if the machine has its own battery, otherwise outlet (a desktop runs on mains power); no source -> None.
    Entries with scope 'Device' (mouse, dock, controller) belong to peripherals and do not count"""
    states = []; has_battery = False
    for folder in glob.glob(os.path.join(root, 'sys', 'class', 'power_supply', '*')):
        if _read(folder, 'scope') == 'Device': continue
        kind = _read(folder, 'type')
        if kind == 'Battery': has_battery = True
        elif kind in EXTERNAL_SOURCES and _read(folder, 'online') is not None: states.append(_read(folder, 'online') == '1')
    if not states: return None
    return 'ac' if any(states) or not has_battery else 'battery'


def source():
    if os.name == 'nt': return windows()
    if os.path.isdir('/sys/class/power_supply'): return linux()
    return None
