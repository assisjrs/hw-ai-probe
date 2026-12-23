"""Is the screen on? A laptop with the screen off may measure lower with the programs still running (Windows calls it modern standby), so
every benchmark says it in screen_state (ADR-0031).
  state() → 'on' | 'off' | 'none' (no screen is connected) | None (unknown; always on macOS)
  over(before, after) → the state of a whole measurement: the same value, or 'changed'; None when either is unknown
Read-only, standard library only."""
import ctypes, glob, os, platform, threading, uuid

DISPLAY_STATE = uuid.UUID('6fe69556-704a-47a0-8f24-c28d936fda47')     # GUID_CONSOLE_DISPLAY_STATE of the Windows SDK
DEVICE_NOTIFY_CALLBACK = 2
ANSWER_WAIT_S = 1.0              # Windows gives the current value as soon as one registers
CHANGED = 'changed'
WARNED = ('off', CHANGED)        # the states whose measurements may not compare with the others


def over(before, after):
    if before is None or after is None: return None
    return before if before == after else CHANGED


def from_windows_display(value):
    """GUID_CONSOLE_DISPLAY_STATE: 0 off, 1 on, 2 dimmed"""
    return {0: 'off', 1: 'on', 2: 'on'}.get(value)


def windows():
    """the state of the display of the console, which Windows only tells to who registers for its changes: registers, takes the first
    answer and leaves. No administrator and no window needed"""
    class Setting(ctypes.Structure): _fields_ = [('id', ctypes.c_ubyte * 16), ('size', ctypes.c_uint32), ('value', ctypes.c_uint32)]
    try:
        powrprof = ctypes.WinDLL('powrprof'); kind = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)
        class Subscriber(ctypes.Structure): _fields_ = [('callback', kind), ('context', ctypes.c_void_p)]
        register, leave = powrprof.PowerSettingRegisterNotification, powrprof.PowerSettingUnregisterNotification
    except (AttributeError, OSError): return None
    register.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]; register.restype = ctypes.c_uint32
    leave.argtypes = [ctypes.c_void_p]; leave.restype = ctypes.c_uint32
    values, answered = [], threading.Event()
    def told(_context, _event, setting):
        if setting: values.append(ctypes.cast(setting, ctypes.POINTER(Setting)).contents.value); answered.set()
        return 0
    subscriber, handle = Subscriber(kind(told), None), ctypes.c_void_p()
    if register((ctypes.c_ubyte * 16).from_buffer_copy(DISPLAY_STATE.bytes_le), DEVICE_NOTIFY_CALLBACK, ctypes.byref(subscriber), ctypes.byref(handle)) != 0: return None
    try: answered.wait(ANSWER_WAIT_S)
    finally: leave(handle)                                             # waits for a callback that is running
    return from_windows_display(values[-1]) if values else None


def _read(folder, name):
    try:
        with open(os.path.join(folder, name), encoding='utf-8') as f: return f.read().strip().lower()
    except OSError: return None


def linux(root='/'):
    """the state by the connectors the kernel shows in sysfs (DRM), with or without a desktop: one connected screen that is lit is enough
    for 'on'. A machine whose connectors are all empty has 'none'; no connector, or a card that lists none, is unknown"""
    drm = os.path.join(root, 'sys', 'class', 'drm')
    cards = [d for d in glob.glob(os.path.join(drm, 'card*')) if os.path.basename(d)[4:].isdigit()]
    connectors = [d for d in glob.glob(os.path.join(drm, 'card*-*')) if 'writeback' not in os.path.basename(d).lower()]   # writeback: memory, not a screen
    if not connectors: return None
    states = []
    for d in connectors:
        status = _read(d, 'status')
        if status == 'disconnected': continue
        power = _read(d, 'dpms')
        if status != 'connected' or power is None: states.append(None)
        else: states.append('on' if power == 'on' and _read(d, 'enabled') != 'disabled' else 'off')
    if 'on' in states: return 'on'
    if None in states: return None
    if states: return 'off'
    silent = [c for c in cards if not any(d.startswith(c + '-') for d in connectors)]
    return None if silent else 'none'


def state():
    system = platform.system()
    return windows() if system == 'Windows' else linux() if system == 'Linux' else None
