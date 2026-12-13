"""os testes de test_contract.py que leem a máquina de verdade (o resultado varia por máquina; só o formato e a conferência)."""
import hashlib, json, os

import pytest

from hw_ai_probe import benchmarks, contract, inventory, sentinel, usage

# a impressão digital de cada versão do contrato: mudou um campo sem subir a versão (e migrar os arquivos guardados)? quebra aqui


@pytest.mark.skipif(os.name != 'nt', reason='a máquina oficial principal é o Windows')
def test_as_saidas_de_verdade_desta_maquina(tmp_path):
    assert contract.validar(inventory.levantar(), 'inventory') == []
    assert contract.validar(usage.ler(), 'get usage') == []
    assert contract.validar(benchmarks.memoria(tamanho_mb=16), 'run benchmark memory') == []
    assert contract.validar(benchmarks.disco(str(tmp_path), tamanho_mb=8), 'run benchmark disk') == []
    from hw_ai_probe import ai
    from hw_ai_probe.inventory import common
    assert contract.validar(ai.declarada(inventory.levantar(), ctx=common.Ctx()), 'get capability') == []   # rápido: nada roda nos chips
