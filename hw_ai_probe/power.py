"""The current power source: wall outlet ('ac'), battery ('battery') or unknown (None). On a laptop running on battery the measurements
drop 30-60%: anyone comparing results needs to know (ADR-0006). And the power profile the clocks follow (profile(): (name, where it
was read) or None), which on a laptop moves the measurements more than the operating system does (ADR-0018). Read-only, standard
library only."""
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


WINDOWS_PLANS = {'381b4222-f694-41f0-9685-ff5bb260df2e': 'balanced', '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c': 'high_performance',
                 'a1841308-3541-4fab-bc81-f71556f20b4a': 'power_saver', 'e9a42b02-d5df-448d-aa00-03f14749eb61': 'ultimate_performance'}
LINUX_PROFILES = (('sys/firmware/acpi/platform_profile', 'platform_profile'),                      # the firmware profile of the laptop
                  ('sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference', 'energy_performance_preference'),
                  ('sys/devices/system/cpu/cpu0/cpufreq/scaling_governor', 'cpufreq_governor'))


def from_windows_scheme(guid):
    """the active power plan by its id: the built-in plans by their English name (Windows translates the names), any other one 'custom'"""
    if not guid: return None
    return WINDOWS_PLANS.get(str(guid).strip('{}').lower(), 'custom'), 'power_plan'


def windows_scheme():
    """the id of the active power plan (PowerGetActiveScheme), or None"""
    class Guid(ctypes.Structure):
        _fields_ = [('a', ctypes.c_uint32), ('b', ctypes.c_uint16), ('c', ctypes.c_uint16), ('d', ctypes.c_ubyte * 8)]
    try:
        powrprof = ctypes.WinDLL('powrprof'); k32 = ctypes.WinDLL('kernel32'); g = ctypes.POINTER(Guid)()
        powrprof.PowerGetActiveScheme.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(Guid))]
        powrprof.PowerGetActiveScheme.restype = ctypes.c_uint32; k32.LocalFree.argtypes = [ctypes.c_void_p]
        if powrprof.PowerGetActiveScheme(None, ctypes.byref(g)) != 0 or not g: return None
        try:
            x = g.contents; d = bytes(x.d)
            return f'{x.a:08x}-{x.b:04x}-{x.c:04x}-{d[:2].hex()}-{d[2:].hex()}'
        finally: k32.LocalFree(g)
    except (AttributeError, OSError): return None


def linux_profile(root='/'):
    """(name, where it was read): the firmware profile; else the CPU energy preference; else the cpufreq governor; None without any"""
    for rel, where in LINUX_PROFILES:
        value = _read(os.path.join(root, *rel.split('/')[:-1]), rel.split('/')[-1])
        if value: return value, where
    return None


def profile(system=None):
    """the power profile now: (name, where it was read) or None (unknown). Windows: only the power plan; the power mode of Windows 11
    (an overlay on the plan, set by the slider) is not read, so 'balanced' can hide a slider on best performance or on efficiency"""
    if (system or os.name) == 'nt': return from_windows_scheme(windows_scheme())
    return linux_profile()                           # None where the files do not exist (no /sys: macOS and others)


def source():
    if os.name == 'nt': return windows()
    if os.path.isdir('/sys/class/power_supply'): return linux()
    return None
