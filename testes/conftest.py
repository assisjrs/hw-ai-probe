"""Os testes nunca leem a configuração de verdade da lib (~/.hw-ai-probe/config.json: os Pythons dos backends desta
máquina) nem as variáveis HW_AI_PROBE_PYTHON_*: cada teste diz a configuração que quer."""
import os, sys
import pytest

# testes/guardas (privacidade, licença, documentação, sem rede, contrato, núcleo sem marca) rodam primeiro;
# testes/unidade (dados falsos, rápidos); testes/integracao (a máquina de verdade: varia por máquina, confere só formato e conferência)
PASTA = os.path.dirname(os.path.abspath(__file__))
ORDEM = ('guardas', 'unidade', 'integracao')
sys.path.insert(0, os.path.join(PASTA, 'unidade'))        # os dados falsos (test_inv_levantar.ctx_falso…) servem às três pastas


def pytest_collection_modifyitems(items):
    def pasta(item):
        partes = os.path.relpath(str(item.fspath), PASTA).split(os.sep)
        return ORDEM.index(partes[0]) if partes[0] in ORDEM else len(ORDEM)
    items.sort(key=pasta)                                   # estável: dentro de cada pasta, a ordem de sempre

SOFTWARE = {'index': 0, 'name': 'Basic Render', 'luid': '0x0_0x0', 'dedicated_mb': 0, 'shared_mb': 1, 'software': True}


@pytest.fixture(autouse=True)
def sem_configuracao_de_verdade(monkeypatch, tmp_path, request):
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'sem_config.json'))     # a configuração do usuário fica fora em todas as pastas
    for k in [k for k in os.environ if k.startswith('HW_AI_PROBE_PYTHON_')]: monkeypatch.delenv(k)
    if os.sep + 'integracao' + os.sep in str(request.node.fspath): return       # a integração usa as fontes de verdade
    from hw_ai_probe.inventario import dxgi                      # os adaptadores de verdade desta máquina nunca entram num teste
    monkeypatch.setattr(dxgi, 'listar', lambda: [SOFTWARE])               # um Windows sempre lista ao menos o adaptador de software
    from hw_ai_probe.inventario import dxcore
    monkeypatch.setattr(dxcore, 'listar', lambda: [])

    from hw_ai_probe.inventario import comum as _comum   # o registro de verdade também fica fora dos testes
    monkeypatch.setattr(_comum, '_registro_padrao', lambda chave, valor: None); monkeypatch.setattr(_comum, '_memoria_padrao', lambda: {})
    from hw_ai_probe.inventario import instrucoes                 # o cpuid, o cache e as classes de núcleo de verdade também
    monkeypatch.setattr(instrucoes, 'cpuid', lambda folha, subfolha=0: None)
    monkeypatch.setattr(_comum, '_cache_padrao', lambda: None); monkeypatch.setattr(_comum, '_classes_padrao', lambda: None)