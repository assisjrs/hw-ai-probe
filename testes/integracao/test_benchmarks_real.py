"""os testes de test_benchmarks.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import hashlib, os

import pytest

from hw_ai_probe import benchmarks
from hw_ai_probe.console import Erro

CHAVES = {'benchmark', 'device', 'result', 'elapsed_s', 'checked', 'check'}


def test_leitura_real_sem_cache_confere_o_hash_ou_recusa_com_oserror(tmp_path):
    arq = tmp_path / 'amostra.bin'; dados = os.urandom(3 * benchmarks.MB); arq.write_bytes(dados)
    try: h, seg = benchmarks._ler_sem_cache(str(arq), benchmarks.PEDACO_DISCO)
    except OSError: pytest.skip('this system or folder refuses unbuffered reads (the fallback covers it)')
    assert h == hashlib.sha256(dados).hexdigest() and seg > 0


def test_benchmarks_reais_pequenos_dao_o_formato_e_conferem(tmp_path):
    m = benchmarks.memoria(tamanho_mb=16, tempo_alvo_s=0.05)
    d = benchmarks.disco(str(tmp_path), tamanho_mb=16)
    assert m['checked'] is True and d['checked'] is True and m['result']['thread_count'] >= 1
    assert d['result']['read_mode'] in ('unbuffered', 'buffered') and CHAVES <= set(m) and CHAVES <= set(d) and os.listdir(tmp_path) == []
