"""Instruções da CPU. Linux: das flags do /proc/cpuinfo. Windows, sem dependência: IsProcessorFeaturePresent (ctypes),
que só cobre o que a Microsoft numerou: MMX, SSE, SSE2, SSE3, SSSE3, SSE4.1, SSE4.2, AVX, AVX2, AVX-512F e, em ARM, NEON e produto escalar.
NÃO dá para saber só pela API: FMA, F16C, AVX-VNNI, AVX512-VNNI/BF16/FP16, AMX, BMI. Se o NumPy estiver à mão no mesmo Python
(nunca exigido, nunca importado na carga), usa-se o que ele mesmo detectou (__cpu_features__) para acrescentar essas, depois das da API.
Os nomes seguem uma forma só nos dois sistemas (minúsculas: sse4_1, avx2, avx512f, amx_tile, neon…)."""
import os

PF_WINDOWS = ((3, 'mmx'), (6, 'sse'), (10, 'sse2'), (13, 'sse3'), (36, 'ssse3'), (37, 'sse4_1'), (38, 'sse4_2'), (39, 'avx'),
              (40, 'avx2'), (41, 'avx512f'), (19, 'neon'), (43, 'dotprod'))
FLAGS_LINUX = {'mmx': 'mmx', 'sse': 'sse', 'sse2': 'sse2', 'pni': 'sse3', 'ssse3': 'ssse3', 'sse4_1': 'sse4_1', 'sse4_2': 'sse4_2',
               'avx': 'avx', 'avx2': 'avx2', 'fma': 'fma', 'f16c': 'f16c', 'bmi2': 'bmi2', 'avx512f': 'avx512f',
               'avx512_vnni': 'avx512_vnni', 'avx512_bf16': 'avx512_bf16', 'avx512_fp16': 'avx512_fp16', 'avx_vnni': 'avx_vnni',
               'amx_tile': 'amx_tile', 'amx_int8': 'amx_int8', 'amx_bf16': 'amx_bf16', 'asimd': 'neon', 'asimddp': 'dotprod', 'sve': 'sve'}
# NumPy (__cpu_features__) → nome canônico. As chaves abaixo existem no NumPy 2.5; AVXVNNI, AMXTILE, AMXINT8 e AMXBF16 NÃO aparecem nele
# hoje: foram mapeadas por inferência (mesmo nome sem sublinhado, como as demais) e só valem se uma versão futura as expuser.
FLAGS_NUMPY = {'MMX': 'mmx', 'SSE': 'sse', 'SSE2': 'sse2', 'SSE3': 'sse3', 'SSSE3': 'ssse3', 'SSE41': 'sse4_1', 'SSE42': 'sse4_2',
               'AVX': 'avx', 'AVX2': 'avx2', 'FMA3': 'fma', 'F16C': 'f16c', 'BMI2': 'bmi2', 'AVX512F': 'avx512f',
               'AVX512VNNI': 'avx512_vnni', 'AVX512BF16': 'avx512_bf16', 'AVX512FP16': 'avx512_fp16',
               'AVXVNNI': 'avx_vnni', 'AMXTILE': 'amx_tile', 'AMXINT8': 'amx_int8', 'AMXBF16': 'amx_bf16',  # por inferência
               'ASIMD': 'neon', 'ASIMDDP': 'dotprod', 'SVE': 'sve'}
_INT8 = {'avx2', 'avx_vnni', 'avx512_vnni', 'amx_int8', 'neon', 'dotprod'}
_BF16 = {'avx512_bf16', 'amx_bf16'}


def de_flags(flags):
    """flags do /proc/cpuinfo → nomes canônicos, na ordem em que vieram, sem repetir"""
    return list(dict.fromkeys(FLAGS_LINUX[f] for f in flags if f in FLAGS_LINUX))


def do_numpy():
    """o que o NumPy detectou (nomes canônicos); [] se ele não existe ou algo vier estranho. Importa só quando chamada."""
    try:
        import importlib
        for caminho in ('numpy._core._multiarray_umath', 'numpy.core._multiarray_umath'):   # 2.x, depois 1.x
            try: feitas = importlib.import_module(caminho).__cpu_features__
            except (ImportError, AttributeError): continue
            return [FLAGS_NUMPY[k] for k, v in feitas.items() if v is True and k in FLAGS_NUMPY]
    except Exception: pass                                   # qualquer defeito: como se o NumPy não existisse
    return []


# a folha 7 do cpuid — o que o IsProcessorFeaturePresent e o NumPy não dizem (AVX-VNNI, AMX…): (folha, subfolha,
# registrador 0..3 = eax, ebx, ecx, edx, bit) → nome canônico
BITS_CPUID = (((7, 0), 1, 16, 'avx512f'), ((7, 0), 2, 11, 'avx512_vnni'), ((7, 0), 3, 23, 'avx512_fp16'), ((7, 0), 3, 22, 'amx_bf16'),
              ((7, 0), 3, 24, 'amx_tile'), ((7, 0), 3, 25, 'amx_int8'), ((7, 1), 0, 4, 'avx_vnni'), ((7, 1), 0, 5, 'avx512_bf16'))
# void cpuid(int folha, int subfolha, int *saida) na convenção do Windows x64 (rcx, rdx, r8): push rbx; mov eax, ecx; mov ecx, edx;
# cpuid; mov [r8], eax; mov [r8+4], ebx; mov [r8+8], ecx; mov [r8+12], edx; pop rbx; ret — 24 bytes fixos, o mesmo método do py-cpuinfo
CODIGO_CPUID_WIN64 = bytes.fromhex('53' '89c8' '89d1' '0fa2' '418900' '41895804' '41894808' '4189500c' '5b' 'c3')


# o que o sistema habilitou (o XCR0): o cpuid diz o que a CPU tem; sem o estado habilitado, a instrução não roda (ADR-0009)
XCR0_AVX, XCR0_AVX512, XCR0_AMX = 0b110, 0b11100000, (1 << 17) | (1 << 18)
PRECISA_XCR0 = {'avx_vnni': XCR0_AVX, 'avx512f': XCR0_AVX | XCR0_AVX512, 'avx512_vnni': XCR0_AVX | XCR0_AVX512,
                'avx512_fp16': XCR0_AVX | XCR0_AVX512, 'avx512_bf16': XCR0_AVX | XCR0_AVX512,
                'amx_tile': XCR0_AMX, 'amx_int8': XCR0_AMX, 'amx_bf16': XCR0_AMX}


def habilitadas(nomes, xcr0):
    """só os nomes cujo estado o sistema habilitou no XCR0 (AMX ou AVX-512 desligados não inflam o declarado);
    sem saber o XCR0, nenhum que dependa dele"""
    return [n for n in nomes if n not in PRECISA_XCR0 or (xcr0 is not None and xcr0 & PRECISA_XCR0[n] == PRECISA_XCR0[n])]


def de_cpuid(folhas):
    """{(folha, subfolha): (eax, ebx, ecx, edx)} → os nomes canônicos que os bits ligados dizem"""
    return [nome for chave, reg, bit, nome in BITS_CPUID if chave in folhas and folhas[chave][reg] >> bit & 1]


def _executar(codigo, chamar):
    """roda um trecho fixo de código de máquina numa página executável (Windows x64): 'chamar' recebe o endereço; None fora dele ou
    se o sistema não deixar executar a página (a lib segue sem). A página é liberada sempre. W^X: grava como RW e só
    então vira leitura e execução — nunca as duas coisas juntas (evita alarme de antivírus e de políticas corporativas)"""
    import ctypes, platform
    if os.name != 'nt' or ctypes.sizeof(ctypes.c_void_p) != 8 or platform.machine().lower() not in ('amd64', 'x86_64'): return None
    try:
        k32 = ctypes.WinDLL('kernel32')
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]; k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]; k32.VirtualFree.restype = ctypes.c_int
        k32.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
        k32.VirtualProtect.restype = ctypes.c_int
        pagina = k32.VirtualAlloc(None, len(codigo), 0x3000, 0x04)           # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE
        if not pagina: return None
        try:
            ctypes.memmove(pagina, codigo, len(codigo)); antes = ctypes.c_ulong()
            if not k32.VirtualProtect(pagina, len(codigo), 0x20, ctypes.byref(antes)): return None   # PAGE_EXECUTE_READ
            k32.FlushInstructionCache(ctypes.c_void_p(-1), ctypes.c_void_p(pagina), ctypes.c_size_t(len(codigo)))
            return chamar(pagina)
        finally: k32.VirtualFree(pagina, 0, 0x8000)                         # MEM_RELEASE
    except (AttributeError, OSError, ValueError): return None


def cpuid(folha, subfolha=0):
    """(eax, ebx, ecx, edx) do cpuid (Windows x64); None sem ele"""
    import ctypes
    def chamar(pagina):
        f = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32 * 4))(pagina)
        saida = (ctypes.c_uint32 * 4)(); f(folha, subfolha, ctypes.byref(saida)); return tuple(saida)
    return _executar(CODIGO_CPUID_WIN64, chamar)


def xcr0():
    """o XCR0 (o estado que o sistema habilitou: AVX, AVX-512, AMX) pela API do Windows (GetEnabledXStateFeatures, do Windows 7 SP1
    em diante), sem código de máquina; None fora do Windows ou sem a API"""
    import ctypes
    if os.name != 'nt': return None
    try:
        f = ctypes.WinDLL('kernel32').GetEnabledXStateFeatures
        f.argtypes = []; f.restype = ctypes.c_uint64
        return int(f())
    except (AttributeError, OSError): return None


def do_cpuid():
    """os nomes da folha 7 (subfolhas 0 e 1) pelo cpuid, se a CPU tiver essa folha; [] sem cpuid"""
    base = cpuid(0, 0)
    if not base or base[0] < 7: return []
    return habilitadas(de_cpuid({(7, 0): cpuid(7, 0), (7, 1): cpuid(7, 1)}), xcr0())


def do_windows():
    try:
        import ctypes
        f = ctypes.windll.kernel32.IsProcessorFeaturePresent
        api = [nome for cod, nome in PF_WINDOWS if f(cod)]
    except (AttributeError, OSError, ImportError): return []
    return list(dict.fromkeys(api + do_numpy() + do_cpuid()))   # as da API primeiro, depois as extras (NumPy, cpuid), sem repetir


def precisoes_cpu(instrucoes):
    s = set(instrucoes)
    return ['fp32'] + (['bf16'] if s & _BF16 else []) + (['int8'] if s & _INT8 else [])
