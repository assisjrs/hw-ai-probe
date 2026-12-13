"""Processos do sistema operacional.
  pais() → {pid: pid do pai} de todos os processos (Windows: Toolhelp32, sem PowerShell, ~5 ms; Linux: /proc)"""
import os


def pais():
    """{pid: pid do pai} de todos os processos (Windows: Toolhelp32, sem PowerShell: ~5 ms)"""
    if os.name != 'nt':
        out = {}
        try: pastas = os.listdir('/proc')
        except OSError: return out                                              # sem /proc (macOS): nenhum processo lido
        for d in pastas:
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
