"""Operating system processes.
  parents_of() -> {pid: parent pid} of all processes (Windows: Toolhelp32, no PowerShell, ~5 ms; Linux: /proc; macOS: ps)
  memory_mb(pid) -> (RAM in use now, the most it had) of one process; tree_memory_mb(pid) -> the same for it and all its descendants
  read() -> the memory of every process, the biggest first (Windows: one table of the system, ~5 ms, without opening any process; Linux: /proc)"""
import ctypes, os, sys

MB = 1048576
BIRTH_TOLERANCE_S = 2.0          # the birth time of a process comes rounded, to the second on some systems

SYSTEM_PROCESSES = 5             # SystemProcessInformation, the table of NtQuerySystemInformation
TABLE_TOO_SMALL = 0xC0000004     # STATUS_INFO_LENGTH_MISMATCH: the size it asks for comes back
TABLE_SPARE, TABLE_ATTEMPTS = 65536, 5       # processes start between asking for the size and reading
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
    return _parents_windows()


def _parents_windows():
    from ctypes import wintypes
    class PE(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', ctypes.c_wchar * 260)]
    k = ctypes.WinDLL('kernel32')      # its own: the argtypes set in ctypes.windll are shared, and two threads would swap each other's PE
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE; k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    for f in (k.Process32FirstW, k.Process32NextW): f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]; f.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.CreateToolhelp32Snapshot(2, 0); e = PE(); e.dwSize = ctypes.sizeof(PE); out = {}
    if not h or h == ctypes.c_void_p(-1).value: return out                       # INVALID_HANDLE_VALUE
    ok = k.Process32FirstW(h, ctypes.byref(e))
    while ok: out[e.th32ProcessID] = e.th32ParentProcessID; ok = k.Process32NextW(h, ctypes.byref(e))
    k.CloseHandle(h); return out


def _memory_windows(pid):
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
    status = _proc_status('/proc', int(pid)); return status and status[1:]


def _proc_status(root, pid):
    """(name, RAM in MB, the most it has had) of a process of Linux; None when it is gone, ended and not collected yet by its parent, or
    a thread of the kernel (no memory of its own)"""
    try:
        with open(os.path.join(root, str(pid), 'status'), encoding='utf-8', errors='replace') as f: fields = dict(l.split(':', 1) for l in f if ':' in l)
        return fields['Name'].strip(), int(fields['VmRSS'].split()[0]) / 1024, int(fields['VmHWM'].split()[0]) / 1024
    except (OSError, ValueError, IndexError, KeyError): return None


def _row(name, pid, commit, peak_commit, ram, peak_ram):
    """a row of read(), from MB; None stays None"""
    def whole(mb): return None if mb is None else round(mb)
    return {'name': name or None, 'pid': pid, 'commit_used_mb': whole(commit), 'peak_commit_used_mb': whole(peak_commit),
            'memory_used_mb': whole(ram), 'peak_memory_used_mb': whole(peak_ram)}


class _WindowsProcess(ctypes.Structure):
    """SYSTEM_PROCESS_INFORMATION up to the memory fields, with sizes that do not depend on the system that reads it"""
    _fields_ = [('next_offset', ctypes.c_uint32), ('thread_count', ctypes.c_uint32), ('times', ctypes.c_uint64 * 6),
                ('name_bytes', ctypes.c_uint16), ('name_capacity', ctypes.c_uint16), ('name', ctypes.c_void_p), ('priority', ctypes.c_int32),
                ('pid', ctypes.c_size_t), ('parent_pid', ctypes.c_size_t), ('handle_count', ctypes.c_uint32), ('session', ctypes.c_uint32),
                ('key', ctypes.c_size_t), ('peak_virtual', ctypes.c_size_t), ('virtual', ctypes.c_size_t), ('page_faults', ctypes.c_uint32),
                ('peak_working_set', ctypes.c_size_t), ('working_set', ctypes.c_size_t), ('pools', ctypes.c_size_t * 4),
                ('commit', ctypes.c_size_t), ('peak_commit', ctypes.c_size_t)]


def from_windows_table(buffer):
    """the rows of read() from the table of NtQuerySystemInformation; pid 0 is left out (the idle time, not a program)"""
    out, offset = [], 0
    while True:
        p = _WindowsProcess.from_buffer(buffer, offset)
        name = ctypes.string_at(p.name, p.name_bytes).decode('utf-16-le', 'replace') if p.name else None
        if p.pid: out.append(_row(name, p.pid, p.commit / MB, p.peak_commit / MB, p.working_set / MB, p.peak_working_set / MB))
        if not p.next_offset: return out
        offset += p.next_offset


def _windows_rows():
    query = ctypes.WinDLL('ntdll').NtQuerySystemInformation
    query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]; query.restype = ctypes.c_uint32
    needed = ctypes.c_uint32(0)
    for _ in range(TABLE_ATTEMPTS):
        buffer = ctypes.create_string_buffer(needed.value + TABLE_SPARE)
        status = query(SYSTEM_PROCESSES, buffer, len(buffer), ctypes.byref(needed))
        if status == 0: return from_windows_table(buffer)
        if status != TABLE_TOO_SMALL: break
    return []


def from_proc(root='/proc'):
    """the rows of read() on Linux. The kernel does not say how much commit each process holds: null"""
    try: pids = [int(d) for d in os.listdir(root) if d.isdigit()]
    except OSError: return []
    found = ((pid, _proc_status(root, pid)) for pid in pids)
    return [_row(s[0], pid, None, None, *s[1:]) for pid, s in found if s]


def read(rows=None):
    """[{'name', 'pid', 'commit_used_mb', 'peak_commit_used_mb', 'memory_used_mb', 'peak_memory_used_mb'}] of every process, the one that
    holds the most commit first (the most RAM where the commit is unknown, as on Linux); [] on macOS. name: only the name of the
    executable, never its folder or its arguments, which carry personal data (ADR-0033). rows: a reading already made"""
    from hw_ai_probe.inventory.common import sanitize
    if rows is None: rows = _windows_rows() if os.name == 'nt' else from_proc()
    return sanitize(sorted(rows, key=lambda r: (-(r['commit_used_mb'] or 0), -(r['memory_used_mb'] or 0))))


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


def is_zombie(pid, root='/proc'):
    """did the process end and only wait for its parent to collect it (Linux; False elsewhere)?"""
    try:
        with open(os.path.join(root, str(pid), 'stat'), encoding='utf-8', errors='replace') as f: return f.read().rsplit(')', 1)[1].split()[0] == 'Z'
    except (OSError, IndexError): return False


def end_tree(pid, since):
    """ends the process and its descendants, by PID: also the ones in a session of their own, and the ones left by a program that already ended (on
    Windows). since: when the process started (see tree); a child whose pid now belongs to another process is left alone, and whoever calls knows
    that the pid itself is still of its process. Gives {pid: when it started} of what it ended, for whoever wants to see if they are gone"""
    import signal
    from hw_ai_probe import sentinel
    def found(): return {p: start for p in tree(pid, since=since) for start in (_born(p),) if start is not None}
    if os.name != 'nt':                                             # stopped, it opens no child between the reading of the tree and its end
        try: os.kill(pid, signal.SIGSTOP)
        except OSError: pass
    born = found()
    sentinel._end_tree(pid)
    if os.name == 'nt': born = {**found(), **born}                  # there a child keeps the pid of its dead parent: the late ones are seen now
    for p, start in born.items():
        if p != pid and sentinel.process_alive(p, start): sentinel._end_tree(p)
    return born


def tree_memory_mb(pid, since=None):
    """(RAM the process and its descendants use together now, the most a single one of them has had), in MB; None when none can be
    read. since: see tree"""
    readings = [m for m in map(memory_mb, tree(pid, since=since)) if m]
    return (sum(now for now, _ in readings), max(peak for _, peak in readings)) if readings else None
