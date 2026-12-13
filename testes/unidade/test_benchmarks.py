"""Benchmarks rápidos de memória e disco, só biblioteca padrão, sempre com conferência automática."""
import hashlib, os

import pytest

from hw_ai_probe import benchmarks
from hw_ai_probe.console import Erro

CHAVES = {'benchmark', 'device', 'result', 'elapsed_s', 'checked', 'check'}


def test_memoria_devolve_o_formato_e_confere_o_hash():
    r = benchmarks.memoria(tamanho_mb=4, tempo_alvo_s=0.05)
    assert CHAVES <= set(r) and r['benchmark'] == 'memory' and r['device'] == 'memory' and set(r['result']) >= {'copy_gb_s'}
    assert r['checked'] is True and 'sha256' in r['check'] and r['elapsed_s'] > 0
    assert r['result']['copy_gb_s'] > 0 and r['result']['read_write_gb_s'] == pytest.approx(2 * r['result']['copy_gb_s'], rel=0.01)
    assert r['result']['block_mb'] == 4 and r['result']['repetition_count'] >= 3


def test_memoria_pega_copia_que_nao_aconteceu():
    r = benchmarks.memoria(tamanho_mb=1, tempo_alvo_s=0.01, copiar=lambda dst, src, threads: None)
    assert r['checked'] is False and 'mismatch' in r['check']


def test_memoria_sem_memoria_vira_erro_com_dica(monkeypatch):
    with pytest.raises(Erro) as e: benchmarks.memoria(tamanho_mb=10 ** 9)
    assert '--size-mb' in e.value.dica


def test_disco_escreve_le_confere_e_apaga(tmp_path):
    r = benchmarks.disco(str(tmp_path), tamanho_mb=4)
    assert CHAVES <= set(r) and r['benchmark'] == 'disk' and r['device'] == 'disk' and set(r['result']) >= {'write_mb_s'}
    assert r['checked'] is True and 'sha256' in r['check'] and r['result']['write_mb_s'] > 0 and r['result']['read_mb_s'] > 0
    assert r['result']['file_mb'] == 4 and os.listdir(tmp_path) == []                      # o arquivo temporário foi apagado


def test_disco_pega_leitura_sem_cache_diferente_da_escrita_e_ainda_apaga(tmp_path):
    r = benchmarks.disco(str(tmp_path), tamanho_mb=1, sem_cache=lambda caminho, bloco: ('0' * 64, 0.1))
    assert r['checked'] is False and 'mismatch' in r['check'] and os.listdir(tmp_path) == []


def test_disco_pede_a_pasta_e_nunca_escolhe_sozinho(tmp_path):
    with pytest.raises(Erro) as e: benchmarks.disco(None)
    assert '--folder' in e.value.dica
    with pytest.raises(Erro) as e: benchmarks.disco(str(tmp_path / 'nao_existe'))
    assert 'folder' in e.value.mensagem


def test_disco_nao_mostra_pasta_do_usuario(tmp_path):
    r = benchmarks.disco(str(tmp_path), tamanho_mb=1, home=str(tmp_path.parent))
    assert r['folder'].startswith('~')


# ---------------- memória em várias threads ----------------
def test_fatias_cobrem_todos_os_bytes_uma_vez_mesmo_com_tamanho_desigual():
    for n, k in ((1003, 7), (10, 3), (5, 8), (0, 4), (1048576, 8), (7, 1)):
        fatias = benchmarks._fatias(n, k)
        assert len(fatias) <= k and (len(fatias) >= 1 or n == 0)
        pos = 0
        for ini, fim in fatias:
            assert ini == pos and fim > ini; pos = fim                                     # contíguas, sem buraco nem sobreposição
        assert pos == n


def test_copia_em_threads_reproduz_o_bloco_e_cada_byte_e_copiado_uma_vez(monkeypatch):
    n = 1003 * 1024 + 17                                                                   # tamanho que não divide pelas threads
    origem = os.urandom(n); destino = bytearray(n); chamadas = []
    real = benchmarks.ctypes.memmove

    def espia(dst, src, tam): chamadas.append((dst, tam)); return real(dst, src, tam)
    benchmarks._copiar_em_threads(destino, origem, 7, mover=espia)
    assert bytes(destino) == origem and len(chamadas) == 7 and sum(t for _, t in chamadas) == n
    base = min(d for d, _ in chamadas)
    faixas = sorted((d - base, d - base + t) for d, t in chamadas)
    assert all(a[1] == b[0] for a, b in zip(faixas, faixas[1:]))                           # sem sobreposição nem vão


def test_memoria_usa_threads_do_pedido_e_devolve_no_resultado():
    r = benchmarks.memoria(tamanho_mb=2, tempo_alvo_s=0.01, threads=3)
    assert r['checked'] is True and r['result']['thread_count'] == 3


def test_memoria_threads_padrao_e_o_menor_entre_cpus_e_o_teto(monkeypatch):
    monkeypatch.setattr(benchmarks.os, 'cpu_count', lambda: 64)
    assert benchmarks._threads_padrao() == benchmarks.THREADS_MAXIMAS
    monkeypatch.setattr(benchmarks.os, 'cpu_count', lambda: 2)
    assert benchmarks._threads_padrao() == 2
    monkeypatch.setattr(benchmarks.os, 'cpu_count', lambda: None)
    assert benchmarks._threads_padrao() == 1


def test_memoria_passa_as_threads_ao_copiador_injetado_e_pega_copia_errada():
    vistos = []

    def copiador_ruim(dst, src, threads): vistos.append(threads); dst[:1] = b'\x00' if src[:1] != b'\x00' else b'\x01'
    r = benchmarks.memoria(tamanho_mb=1, tempo_alvo_s=0.01, threads=4, copiar=copiador_ruim)
    assert set(vistos) == {4} and r['checked'] is False and 'mismatch' in r['check']


# ---------------- disco sem o cache do sistema ----------------
def test_arquivo_de_teste_tem_tamanho_multiplo_do_alinhamento():
    assert benchmarks.MB % benchmarks.ALINHAMENTO == 0 and benchmarks.PEDACO_DISCO % benchmarks.ALINHAMENTO == 0
    for mb in (1, 3, 5, 256): assert benchmarks._tamanho_do_arquivo(mb) % benchmarks.ALINHAMENTO == 0


def test_disco_usa_a_leitura_sem_cache_quando_funciona_e_tira_o_aviso_do_cache(tmp_path):
    tamanhos = []

    def sem_cache(caminho, bloco):
        tamanhos.append(os.path.getsize(caminho))
        return benchmarks._hash_do_arquivo(caminho, bloco), 0.5
    r = benchmarks.disco(str(tmp_path), tamanho_mb=3, sem_cache=sem_cache)
    assert r['checked'] is True and r['result']['read_mode'] == 'unbuffered' and tamanhos == [3 * benchmarks.MB]
    assert r['result']['read_mb_s'] == pytest.approx(3 * benchmarks.MB / 1e6 / 0.5, rel=0.01)       # tempo = o devolvido pela leitura
    assert 'bypass' in r['note'] and 'may be served' not in r['note'] and os.listdir(tmp_path) == []


def test_disco_sem_cache_com_hash_errado_falha_a_conferencia_e_apaga(tmp_path):
    r = benchmarks.disco(str(tmp_path), tamanho_mb=1, sem_cache=lambda caminho, bloco: (hashlib.sha256(b'x').hexdigest(), 0.1))
    assert r['checked'] is False and 'mismatch' in r['check'] and os.listdir(tmp_path) == []


@pytest.mark.parametrize('erro', [OSError(22, 'Invalid argument'), PermissionError(13, 'denied'), OSError('not supported here')])
def test_disco_cai_para_leitura_comum_e_avisa_na_nota(tmp_path, erro):
    def recusa(caminho, bloco): raise erro
    r = benchmarks.disco(str(tmp_path), tamanho_mb=2, sem_cache=recusa)
    assert r['checked'] is True and r['result']['read_mode'] == 'buffered' and r['result']['read_mb_s'] > 0
    assert 'operating system cache' in r['note'] and 'could not' in r['note'] and os.listdir(tmp_path) == []


def test_disco_no_modo_comum_ainda_pega_leitura_diferente_da_escrita(tmp_path):
    def recusa(caminho, bloco): raise OSError('no')
    r = benchmarks.disco(str(tmp_path), tamanho_mb=1, sem_cache=recusa, leitor=lambda caminho, bloco: hashlib.sha256(b'outra coisa').hexdigest())
    assert r['checked'] is False and 'mismatch' in r['check'] and os.listdir(tmp_path) == []
