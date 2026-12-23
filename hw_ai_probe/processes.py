"""Operating system processes.
  parents_of() -> {pid: parent pid} of all processes (Windows: Toolhelp32, no PowerShell, ~5 ms; Linux: /proc; macOS: ps)
  memory_mb(pid) -> (RAM in use now, the most it had) of one process; tree_memory_mb(pid) -> the same for it and all its descendants"""
import os, sys

MB = 1048576
BIRTH_TOLERANCE_S = 2.0          # the birth time of a process comes rounded, to the second on some systems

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


def _memory_windows(pid):
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    k = ctypes.WinDLL('kernel32')
    k.OpenProcess.restype = wintypes.HANDLE; k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.OpenProcess(0x1000, False, int(pid))                                  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h: return None
    try:
        c = Counters(); c.cb = ctypes.sizeof(c)
        return (c.WorkingSetSize / MB, c.PeakWorkingSetSize / MB) if k.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb) else None
    finally: k.CloseHandle(h)


def memory_mb(pid):
    """(RAM in use now, the most it has had) of a process, in MB, counting the pages it shares with others (Windows: the working set;
    Linux: VmRSS and VmHWM); None when the process is gone, cannot be read, or on macOS"""
    if os.name == 'nt': return _memory_windows(pid)
    try:
        with open(f'/proc/{int(pid)}/status', encoding='utf-8', errors='replace') as f:
            kb = {l.split(':')[0]: int(l.split()[1]) for l in f if l.startswith(('VmRSS:', 'VmHWM:'))}
        return kb['VmRSS'] / 1024, kb['VmHWM'] / 1024
    except (OSError, ValueError, IndexError, KeyError): return None             # KeyError: ended, not collected yet by its parent


def _born(pid):
    from hw_ai_probe import sentinel
    return sentinel.process_start(pid)


def tree(pid, parents=None, since=None, born=_born):
    """the pid and all its descendants alive now (parents: a parents_of() already read). since: when the pid started (seconds since 1970):
    a process born before it is not its descendant, only one whose dead parent had the same pid (Windows reuses pids and an orphan
    keeps the pid of its parent). born(pid): its birth time, None if unknown"""
    def older(p):
        start = born(p) if since is not None else None
        return start is not None and start < since - BIRTH_TOLERANCE_S
    children = {}
    for child, parent in (parents_of() if parents is None else parents).items(): children.setdefault(parent, []).append(child)
    found, queue = {pid}, [pid]
    while queue:
        for child in children.get(queue.pop(), []):
            if child not in found and not older(child): found.add(child); queue.append(child)
    return found


def tree_memory_mb(pid, since=None):
    """(RAM the process and its descendants use together now, the most a single one of them has had), in MB; None when none can be
    read. since: see tree"""
    readings = [m for m in map(memory_mb, tree(pid, since=since)) if m]
    return (sum(now for now, _ in readings), max(peak for _, peak in readings)) if readings else None
