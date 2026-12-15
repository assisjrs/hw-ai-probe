"""Operating system processes.
  parents_of() -> {pid: parent pid} of all processes (Windows: Toolhelp32, no PowerShell, ~5 ms; Linux: /proc; macOS: ps)"""
import os, sys

PS_TIMEOUT_S = 10                # macOS: ps answers in milliseconds; past this it is stuck and the table stays empty


def from_ps(text):
    """the output of `ps -A -o pid= -o ppid=` → {pid: parent pid}; a line that is not two numbers is left out"""
    out = {}
    for line in (text or '').splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit(): out[int(fields[0])] = int(fields[1])
    return out


def _ps():
    """the pid and the parent pid of every process, one per line and without headers (macOS); None if ps is missing or failed"""
    import subprocess
    try: r = subprocess.run(['ps', '-A', '-o', 'pid=', '-o', 'ppid='], capture_output=True, text=True, timeout=PS_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError): return None
    return r.stdout if r.returncode == 0 else None


def parents_of(system=None, ps=None):
    """{pid: parent pid} of all processes (Windows: Toolhelp32, no PowerShell: ~5 ms). system: sys.platform, to say which
    system this is; ps: the function that gives the output of ps on macOS"""
    if (system or sys.platform) == 'darwin': return from_ps((ps or _ps)())      # macOS has no /proc
    if os.name != 'nt':
        out = {}
        try: folders = os.listdir('/proc')
        except OSError: return out                                              # no /proc: no process read
        for d in folders:
            if d.isdigit():
                try:
                    with open(f'/proc/{d}/stat') as f: out[int(d)] = int(f.read().rsplit(')', 1)[1].split()[1])
                except (OSError, IndexError, ValueError): pass
        return out
    import ctypes
    from ctypes import wintypes
    class PE(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', ctypes.c_wchar * 260)]
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE; k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    for f in (k.Process32FirstW, k.Process32NextW): f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]; f.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.CreateToolhelp32Snapshot(2, 0); e = PE(); e.dwSize = ctypes.sizeof(PE); out = {}
    if not h or h == ctypes.c_void_p(-1).value: return out                       # INVALID_HANDLE_VALUE
    ok = k.Process32FirstW(h, ctypes.byref(e))
    while ok: out[e.th32ProcessID] = e.th32ParentProcessID; ok = k.Process32NextW(h, ctypes.byref(e))
    k.CloseHandle(h); return out
