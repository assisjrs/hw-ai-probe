"""What a job keeps in use, counted by what its process really holds. Not a plugin of the inventory (a leading '_'): the job scripts
load it by its path, in the Python of their runtime; standard library only (ADR-0026)."""
import ctypes, os, sys


def _linux_mb():
    with open('/proc/self/statm', encoding='ascii') as f: return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') // 2 ** 20


def _windows_mb():
    from ctypes import wintypes

    class Counters(ctypes.Structure):                                     # PROCESS_MEMORY_COUNTERS
        _fields_ = [('cb', wintypes.DWORD), ('page_fault_count', wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
            'peak_working_set', 'working_set', 'peak_paged_pool', 'paged_pool', 'peak_non_paged_pool', 'non_paged_pool', 'pagefile', 'peak_pagefile')]
    kernel = ctypes.WinDLL('kernel32'); counters = Counters(); counters.cb = ctypes.sizeof(counters)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb): return None
    return counters.working_set // 2 ** 20


def mb():
    """the memory this process holds in RAM, in MB (Linux and Windows); None where it cannot be read"""
    try: return _linux_mb() if sys.platform.startswith('linux') else _windows_mb() if sys.platform == 'win32' else None
    except (OSError, ValueError, AttributeError): return None


def fill(target_mb, add, held_mb):
    """add() one piece, and one more until held_mb(pieces added) reaches target_mb; returns how many were added (at least one)"""
    count = 0
    while True:
        add(); count += 1
        if held_mb(count) >= target_mb: return count
