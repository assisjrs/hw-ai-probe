"""Benchmarks rápidos, só biblioteca padrão: memória (cópia de um bloco) e disco (escrita e leitura sequencial de um arquivo
temporário). Cada um devolve {"benchmark", "device", "result", "elapsed_s", "checked", "check"}; a conferência é obrigatória:
o hash do que foi lido/copiado tem de bater com o do que foi escrito/original (checked=false diz que não bateu).
Mede, não decide: nada aqui escolhe onde rodar; o disco só roda na pasta que o chamador mandar."""
import ctypes, hashlib, mmap, os, sys, tempfile, threading, time

from hw_ai_probe.console import Erro
from hw_ai_probe.inventory import common

MB = 1048576
BLOCO_PADRAO_MB = 128
TEMPO_ALVO_S = 2.0
REPETICOES_MINIMAS = 3
ARQUIVO_PADRAO_MB = 256
PEDACO_DISCO = 4 * MB
ALINHAMENTO = MB                  # leitura sem cache exige buffer, tamanho e posição múltiplos do setor (512 B a 4 KiB); 1 MiB serve para todos
THREADS_MAXIMAS = 8               # teto das threads da cópia de memória: passar disso quase não soma e só disputa o barramento


def _threads_padrao():
    return max(1, min(os.cpu_count() or 1, THREADS_MAXIMAS))


def _fatias(n, partes):
    """divide n bytes em até `partes` faixas contíguas (ini, fim), sem vão nem sobreposição; as primeiras levam o resto da divisão"""
    partes = max(1, min(int(partes), n)) if n > 0 else 1
    base, resto = divmod(n, partes); fatias, ini = [], 0
    for i in range(partes):
        fim = ini + base + (1 if i < resto else 0)
        if fim > ini: fatias.append((ini, fim))
        ini = fim
    return fatias


def _copiar_em_threads(destino, origem, threads, mover=ctypes.memmove):
    """cada thread copia a sua faixa com memmove (o ctypes solta o GIL na chamada); destino é bytearray, origem é bytes/bytearray"""
    n = len(origem)
    dst = ctypes.addressof((ctypes.c_char * n).from_buffer(destino))
    src = (ctypes.cast(ctypes.c_char_p(origem), ctypes.c_void_p).value if isinstance(origem, bytes)
           else ctypes.addressof((ctypes.c_char * n).from_buffer(origem)))                     # bytes não se copia: pega o endereço do próprio objeto
    fatias = _fatias(n, threads)
    if len(fatias) == 1: mover(dst, src, n); return
    ts = [threading.Thread(target=mover, args=(dst + ini, src + ini, fim - ini)) for ini, fim in fatias]
    for t in ts: t.start()
    for t in ts: t.join()


def memoria(tamanho_mb=BLOCO_PADRAO_MB, tempo_alvo_s=TEMPO_ALVO_S, copiar=_copiar_em_threads, threads=None):
    """copia um bloco de tamanho_mb em memória várias vezes (≥ REPETICOES_MINIMAS, até tempo_alvo_s) em `threads` threads
    (padrão: min(CPUs, THREADS_MAXIMAS)); GB/s = 1e9 bytes por segundo; copiar(destino, origem, threads) é injetável"""
    t0 = time.perf_counter(); n = int(tamanho_mb) * MB; threads = int(threads) if threads else _threads_padrao()
    try:
        destino = bytearray(n); origem = os.urandom(n)
    except (MemoryError, OverflowError, ValueError):
        raise Erro(f'not enough memory for a {tamanho_mb} MB block', 'use a smaller block: --size-mb <number>') from None
    reps, ini = 0, time.perf_counter()
    while reps < REPETICOES_MINIMAS or time.perf_counter() - ini < tempo_alvo_s:
        copiar(destino, origem, threads); reps += 1
    gasto = time.perf_counter() - ini
    igual = hashlib.sha256(destino).digest() == hashlib.sha256(origem).digest()
    copia = reps * n / 1e9 / gasto
    return {'benchmark': 'memory', 'device': 'memory',
            'result': {'copy_gb_s': round(copia, 3), 'read_write_gb_s': round(2 * copia, 3), 'block_mb': int(tamanho_mb), 'repetition_count': reps,
                       'thread_count': threads},
            'elapsed_s': round(time.perf_counter() - t0, 3), 'checked': igual,
            'check': f'sha256 of destination equals sha256 of source ({tamanho_mb} MB)' if igual
                     else 'mismatch: sha256 of destination differs from source (the copy did not reproduce the data)'}


def _ler_descartando(caminho, bloco):
    with open(caminho, 'rb', buffering=0) as f:
        while f.read(bloco): pass


def _hash_do_arquivo(caminho, bloco):
    h = hashlib.sha256()
    with open(caminho, 'rb', buffering=0) as f:
        for parte in iter(lambda: f.read(bloco), b''): h.update(parte)
    return h.hexdigest()


def _ler_sem_cache_windows(caminho, bloco):
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    k.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 1, 3
    SEM_BUFFER, VARREDURA = 0x20000000, 0x08000000                                       # FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
    h = k.CreateFileW(caminho, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, SEM_BUFFER | VARREDURA, None)
    if h is None or h == ctypes.c_void_p(-1).value: raise ctypes.WinError(ctypes.get_last_error())
    mem = k.VirtualAlloc(None, bloco, 0x3000, 0x04)                                      # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE: alinhado à página
    if not mem: k.CloseHandle(h); raise ctypes.WinError(ctypes.get_last_error())
    try:
        vista = memoryview((ctypes.c_char * bloco).from_address(mem)).cast('B')
        sha, gasto, lidos = hashlib.sha256(), 0.0, ctypes.c_uint32(0)
        while True:
            t = time.perf_counter()
            ok = k.ReadFile(h, mem, bloco, ctypes.byref(lidos), None)
            gasto += time.perf_counter() - t                                             # só a leitura entra no tempo; o hash fica de fora
            if not ok: raise ctypes.WinError(ctypes.get_last_error())
            if lidos.value == 0: break
            sha.update(vista[:lidos.value])
        vista.release()
        return sha.hexdigest(), gasto
    finally:
        k.VirtualFree(mem, 0, 0x8000); k.CloseHandle(h)


def _ler_sem_cache_linux(caminho, bloco):
    if not hasattr(os, 'O_DIRECT'): raise OSError('O_DIRECT is not available on this system')
    fd = os.open(caminho, os.O_RDONLY | os.O_DIRECT)
    buf = mmap.mmap(-1, bloco)                                                           # anônimo = alinhado à página
    try:
        sha, gasto = hashlib.sha256(), 0.0
        while True:
            t = time.perf_counter(); n = os.readv(fd, [buf]); gasto += time.perf_counter() - t
            if n == 0: break
            sha.update(memoryview(buf)[:n])
        return sha.hexdigest(), gasto
    finally:
        buf.close(); os.close(fd)


def _ler_sem_cache(caminho, bloco):
    """lê o arquivo inteiro sem passar pelo cache do sistema; devolve (sha256 hex do que foi lido, segundos só de leitura).
    Levanta OSError quando não dá (outro sistema, sistema de arquivos que recusa): quem chama cai na leitura comum."""
    if os.name == 'nt': return _ler_sem_cache_windows(caminho, bloco)
    if sys.platform.startswith('linux'): return _ler_sem_cache_linux(caminho, bloco)
    raise OSError('unbuffered reads are not implemented for this system')


def _tamanho_do_arquivo(tamanho_mb):
    """bytes do arquivo de teste: sempre múltiplo de ALINHAMENTO (a leitura sem cache exige)"""
    return max(1, int(tamanho_mb)) * MB // ALINHAMENTO * ALINHAMENTO


def disco(pasta, tamanho_mb=ARQUIVO_PADRAO_MB, leitor=_hash_do_arquivo, home=None, sem_cache=_ler_sem_cache):
    """escreve (com fsync) e lê um arquivo temporário de tamanho_mb dentro de pasta; MB/s = 1e6 bytes por segundo; o arquivo é apagado.
    A leitura passa por cima do cache do sistema (sem_cache(caminho, bloco) -> (hash, segundos)); se não der, cai na leitura comum
    (leitor(caminho, bloco) -> hash) e avisa na nota"""
    if not pasta: raise Erro('missing --folder', 'pass an existing folder to test: hw-ai-probe run benchmark disk --folder <folder>')
    mostra = common.sanitizar(str(pasta), home=home)
    if not os.path.isdir(pasta): raise Erro(f'folder not found: {mostra}', 'pass an existing folder: --folder <folder>')
    t0 = time.perf_counter(); total = _tamanho_do_arquivo(tamanho_mb); pedaco = os.urandom(min(PEDACO_DISCO, total))
    fd, caminho = tempfile.mkstemp(prefix='hw-ai-probe-bench-', suffix='.tmp', dir=pasta)
    try:
        h, falta = hashlib.sha256(), total
        ini = time.perf_counter()
        with os.fdopen(fd, 'wb', buffering=0) as f:
            while falta > 0:
                parte = pedaco[:falta]; f.write(parte); h.update(parte); falta -= len(parte)
            os.fsync(f.fileno())
        escrita = time.perf_counter() - ini
        modo, motivo = 'unbuffered', None
        try:
            lido, leitura = sem_cache(caminho, PEDACO_DISCO)
        except OSError as e:
            modo, motivo = 'buffered', e.strerror or str(e)
            ini = time.perf_counter(); _ler_descartando(caminho, PEDACO_DISCO); leitura = time.perf_counter() - ini
            lido = leitor(caminho, PEDACO_DISCO)
        igual = lido == h.hexdigest()
    except OSError as e:
        raise Erro(f'could not use the folder: {e.strerror or e}', 'choose a folder with free space and write permission') from None
    finally:
        try: os.remove(caminho)
        except OSError: pass
    nota = ('the read bypassed the operating system cache (unbuffered, sector-aligned), so it reflects the disk itself' if modo == 'unbuffered'
            else f'could not read without the cache ({motivo}); the read may be served from the operating system cache, so it can show more than the disk itself')
    return {'benchmark': 'disk', 'device': 'disk', 'folder': mostra,
            'result': {'write_mb_s': round(total / 1e6 / escrita, 1), 'read_mb_s': round(total / 1e6 / max(leitura, 1e-9), 1),
                       'file_mb': total // MB, 'read_mode': modo},
            'elapsed_s': round(time.perf_counter() - t0, 3), 'checked': igual,
            'check': f'sha256 of the data read back equals sha256 of the data written ({total // MB} MB)' if igual
                     else 'mismatch: sha256 of the data read back differs from the data written',
            'note': nota}
