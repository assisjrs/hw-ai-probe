"""os testes de test_contrato.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import hashlib, json, os

import pytest

from hw_ai_probe import benchmarks, contrato, inventario, sentinela, uso

# a impressão digital de cada versão do contrato: mudou um campo sem subir a versão (e migrar os arquivos guardados)? quebra aqui


@pytest.mark.skipif(os.name != 'nt', reason='a máquina oficial principal é o Windows')
def test_as_saidas_de_verdade_desta_maquina(tmp_path):
    assert contrato.validar(inventario.levantar(), 'inventory') == []
    assert contrato.validar(uso.ler(), 'get usage') == []
    assert contrato.validar(benchmarks.memoria(tamanho_mb=16), 'run benchmark memory') == []
    assert contrato.validar(benchmarks.disco(str(tmp_path), tamanho_mb=8), 'run benchmark disk') == []
    from hw_ai_probe import ia
    from hw_ai_probe.inventario import comum
    assert contrato.validar(ia.declarada(inventario.levantar(), ctx=comum.Ctx()), 'get capability') == []   # rápido: nada roda nos chips
