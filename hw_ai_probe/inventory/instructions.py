"""CPU instructions. Linux: from the /proc/cpuinfo flags. Windows, with no dependency: IsProcessorFeaturePresent (ctypes),
which only covers what Microsoft numbered: MMX, SSE, SSE2, SSE3, SSSE3, SSE4.1, SSE4.2, AVX, AVX2, AVX-512F and, on ARM, NEON and dot product.
The API alone CANNOT tell: FMA, F16C, AVX-VNNI, AVX512-VNNI/BF16/FP16, AMX, BMI. If NumPy is at hand in the same Python
(never required, never imported at load time), what it detected itself (__cpu_features__) is used to add these, after the API ones.
The names follow a single form on both systems (lowercase: sse4_1, avx2, avx512f, amx_tile, neon…)."""
import os

from hw_ai_probe.inventory import common

PF_WINDOWS = ((3, 'mmx'), (6, 'sse'), (10, 'sse2'), (13, 'sse3'), (36, 'ssse3'), (37, 'sse4_1'), (38, 'sse4_2'), (39, 'avx'),
              (40, 'avx2'), (41, 'avx512f'), (19, 'neon'), (43, 'dotprod'))
FLAGS_LINUX = {'mmx': 'mmx', 'sse': 'sse', 'sse2': 'sse2', 'pni': 'sse3', 'ssse3': 'ssse3', 'sse4_1': 'sse4_1', 'sse4_2': 'sse4_2',
               'avx': 'avx', 'avx2': 'avx2', 'fma': 'fma', 'f16c': 'f16c', 'bmi2': 'bmi2', 'avx512f': 'avx512f',
               'avx512_vnni': 'avx512_vnni', 'avx512_bf16': 'avx512_bf16', 'avx512_fp16': 'avx512_fp16', 'avx_vnni': 'avx_vnni',
               'amx_tile': 'amx_tile', 'amx_int8': 'amx_int8', 'amx_bf16': 'amx_bf16', 'asimd': 'neon', 'asimddp': 'dotprod', 'sve': 'sve',
               'neon': 'neon'}          # NEON is 'asimd' on a 64-bit ARM kernel and 'neon' on a 32-bit one
# NumPy (__cpu_features__) → canonical name. The keys below exist in NumPy 2.5; AVXVNNI, AMXTILE, AMXINT8 and AMXBF16 do NOT appear in it
# today: they were mapped by inference (same name without underscore, like the others) and only count if a future version exposes them.
FLAGS_NUMPY = {'MMX': 'mmx', 'SSE': 'sse', 'SSE2': 'sse2', 'SSE3': 'sse3', 'SSSE3': 'ssse3', 'SSE41': 'sse4_1', 'SSE42': 'sse4_2',
               'AVX': 'avx', 'AVX2': 'avx2', 'FMA3': 'fma', 'F16C': 'f16c', 'BMI2': 'bmi2', 'AVX512F': 'avx512f',
               'AVX512VNNI': 'avx512_vnni', 'AVX512BF16': 'avx512_bf16', 'AVX512FP16': 'avx512_fp16',
               'AVXVNNI': 'avx_vnni', 'AMXTILE': 'amx_tile', 'AMXINT8': 'amx_int8', 'AMXBF16': 'amx_bf16',  # by inference
               'ASIMD': 'neon', 'ASIMDDP': 'dotprod', 'SVE': 'sve'}
_INT8 = {'avx2', 'avx_vnni', 'avx512_vnni', 'amx_int8', 'neon', 'dotprod'}
_BF16 = {'avx512_bf16', 'amx_bf16'}
_FP16 = {'avx512_fp16'}          # fp16 arithmetic in the vector unit (F16C only converts)


def from_flags(flags):
    """/proc/cpuinfo flags → canonical names, in the order they came, without repeating"""
    return list(dict.fromkeys(FLAGS_LINUX[f] for f in flags if f in FLAGS_LINUX))


def from_numpy():
    """what NumPy detected (canonical names); [] if it does not exist or something looks odd. Imports only when called, and never
    while a runtime is being imported (common.IMPORT_LOCK)."""
    try:
        import importlib
        for module_name in ('numpy._core._multiarray_umath', 'numpy.core._multiarray_umath'):   # 2.x, then 1.x
            try:
                with common.IMPORT_LOCK: features = importlib.import_module(module_name).__cpu_features__
            except (ImportError, AttributeError): continue
            return [FLAGS_NUMPY[k] for k, v in features.items() if v is True and k in FLAGS_NUMPY]
    except Exception: pass                                   # any defect: as if NumPy did not exist
    return []


# cpuid leaf 7 — what IsProcessorFeaturePresent and NumPy do not say (AVX-VNNI, AMX…): (leaf, subleaf,
# register 0..3 = eax, ebx, ecx, edx, bit) → canonical name
BITS_CPUID = (((1, 0), 2, 12, 'fma'), ((1, 0), 2, 29, 'f16c'), ((7, 0), 1, 8, 'bmi2'), ((7, 0), 1, 16, 'avx512f'), ((7, 0), 2, 11, 'avx512_vnni'), ((7, 0), 3, 23, 'avx512_fp16'), ((7, 0), 3, 22, 'amx_bf16'),
              ((7, 0), 3, 24, 'amx_tile'), ((7, 0), 3, 25, 'amx_int8'), ((7, 1), 0, 4, 'avx_vnni'), ((7, 1), 0, 5, 'avx512_bf16'))
# void cpuid(int leaf, int subleaf, int *output) in the Windows x64 convention (rcx, rdx, r8): push rbx; mov eax, ecx; mov ecx, edx;
# cpuid; mov [r8], eax; mov [r8+4], ebx; mov [r8+8], ecx; mov [r8+12], edx; pop rbx; ret — 24 fixed bytes, the same method as py-cpuinfo
CPUID_CODE_WIN64 = bytes.fromhex('53' '89c8' '89d1' '0fa2' '418900' '41895804' '41894808' '4189500c' '5b' 'c3')


# what the system enabled (XCR0): cpuid says what the CPU has; without the enabled state, the instruction does not run (ADR-0009)
XCR0_AVX, XCR0_AVX512, XCR0_AMX = 0b110, 0b11100000, (1 << 17) | (1 << 18)
NEEDS_XCR0 = {'fma': XCR0_AVX, 'f16c': XCR0_AVX, 'avx_vnni': XCR0_AVX, 'avx512f': XCR0_AVX | XCR0_AVX512, 'avx512_vnni': XCR0_AVX | XCR0_AVX512,
                'avx512_fp16': XCR0_AVX | XCR0_AVX512, 'avx512_bf16': XCR0_AVX | XCR0_AVX512,
                'amx_tile': XCR0_AMX, 'amx_int8': XCR0_AMX, 'amx_bf16': XCR0_AMX}


def enabled(names, xcr0):
    """only the names whose state the system enabled in XCR0 (AMX or AVX-512 turned off do not inflate the declared value);
    without knowing XCR0, none that depends on it"""
    return [n for n in names if n not in NEEDS_XCR0 or (xcr0 is not None and xcr0 & NEEDS_XCR0[n] == NEEDS_XCR0[n])]


def names_from_leaves(leaves):
    """{(leaf, subleaf): (eax, ebx, ecx, edx)} → the canonical names that the set bits say"""
    return [name for key, reg, bit, name in BITS_CPUID if key in leaves and leaves[key][reg] >> bit & 1]


def _execute_code(code, call):
    """runs a fixed piece of machine code in an executable page (Windows x64): 'call' receives the address; None outside it or
    if the system does not allow executing the page (the library goes on without it). The page is always released. W^X: written as RW and only
    then turned into read and execute — never both at once (avoids antivirus and corporate policy alarms)"""
    import ctypes, platform
    if os.name != 'nt' or ctypes.sizeof(ctypes.c_void_p) != 8 or platform.machine().lower() not in ('amd64', 'x86_64'): return None
    try:
        k32 = ctypes.WinDLL('kernel32')
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]; k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]; k32.VirtualFree.restype = ctypes.c_int
        k32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
        k32.VirtualProtect.restype = ctypes.c_int
        page = k32.VirtualAlloc(None, len(code), 0x3000, 0x04)           # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE
        if not page: return None
        try:
            ctypes.memmove(page, code, len(code)); before = ctypes.c_ulong()
            if not k32.VirtualProtect(page, len(code), 0x20, ctypes.byref(before)): return None   # PAGE_EXECUTE_READ
            k32.FlushInstructionCache(ctypes.c_void_p(-1), ctypes.c_void_p(page), ctypes.c_size_t(len(code)))
            return call(page)
        finally: k32.VirtualFree(page, 0, 0x8000)                         # MEM_RELEASE
    except (AttributeError, OSError, ValueError): return None


def cpuid(leaf, subleaf=0):
    """(eax, ebx, ecx, edx) of cpuid (Windows x64); None without it"""
    import ctypes
    def call(page):
        f = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32 * 4))(page)
        output = (ctypes.c_uint32 * 4)(); f(leaf, subleaf, ctypes.byref(output)); return tuple(output)
    return _execute_code(CPUID_CODE_WIN64, call)


def xcr0():
    """XCR0 (the state the system enabled: AVX, AVX-512, AMX) through the Windows API (GetEnabledXStateFeatures, from Windows 7 SP1
    onwards), with no machine code; None outside Windows or without the API"""
    import ctypes
    if os.name != 'nt': return None
    try:
        f = ctypes.WinDLL('kernel32').GetEnabledXStateFeatures
        f.argtypes = []; f.restype = ctypes.c_uint64
        return int(f())
    except (AttributeError, OSError): return None


def from_cpuid():
    """the names from leaf 1 (fma, f16c) and leaf 7 (subleaves 0 and 1) through cpuid, so they do not depend on NumPy; [] without
    cpuid"""
    base = cpuid(0, 0)
    if not base or base[0] < 1: return []
    leaves = {(1, 0): cpuid(1, 0)}
    if base[0] >= 7: leaves.update({(7, 0): cpuid(7, 0), (7, 1): cpuid(7, 1)})
    return enabled(names_from_leaves({k: v for k, v in leaves.items() if v}), xcr0())


def from_windows():
    try:
        import ctypes
        f = ctypes.windll.kernel32.IsProcessorFeaturePresent
        api = [name for code, name in PF_WINDOWS if f(code)]
    except (AttributeError, OSError, ImportError): return []
    return list(dict.fromkeys(api + from_numpy() + from_cpuid()))   # the API ones first, then the extras (NumPy, cpuid), without repeating


def cpu_precisions(instruction_flags):
    s = set(instruction_flags)
    return ['fp32'] + (['fp16'] if s & _FP16 else []) + (['bf16'] if s & _BF16 else []) + (['int8'] if s & _INT8 else [])
