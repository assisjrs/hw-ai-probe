"""O console de linha de comando, todo em inglês: comandos, ajuda, erros e JSON (artefatos de contato com outras pessoas e
máquinas): <verbo> <recurso> [nome...] [--opção valor] [-o json] [-- comando...]. O console não sabe de hardware (outro
programa pode reutilizá-lo); a saída em JSON é estável para uma IA ler,
e todo erro diz o que fazer."""
import json

import pytest

from hw_ai_probe.console import Console, Erro


@pytest.fixture
def con():
    c = Console('teste', '1.2.3', 'test console')

    @c.comando('get', 'chips', 'list the chips', apelidos=('chip',))
    def _chips(nomes, opcoes, resto):
        linhas = [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}, {'id': 'cpu', 'type': 'cpu', 'memory_gb': None}]
        return [l for l in linhas if not nomes or l['id'] in nomes]

    @c.comando('describe', 'chip', 'um chip em detalhe', opcoes=('detail',))
    def _descreve(nomes, opcoes, resto):
        if not nomes: raise Erro('missing chip name', 'list the names with: teste get chips')
        return {'id': nomes[0], 'backends': ['cuda', 'vulkan'], 'detail': opcoes.get('detail', False)}

    @c.comando('exec', 'chip', 'roda um comando no chip', opcoes=('timeout',))
    def _exec(nomes, opcoes, resto):
        return {'chip': nomes[0], 'timeout': opcoes.get('timeout'), 'command': resto}

    return c


def _roda(con, capsys, *argv):
    cod = con.rodar(list(argv)); out = capsys.readouterr(); return cod, out.out, out.err


def test_get_lista_em_tabela_com_cabecalho(con, capsys):
    cod, out, _ = _roda(con, capsys, 'get', 'chips')
    linhas = out.strip().split('\n')
    assert cod == 0 and linhas[0].split() == ['ID', 'TYPE', 'MEMORY_GB'] and linhas[1].split() == ['gpu0', 'gpu', '8']
    assert linhas[2].split() == ['cpu', 'cpu', '-']                                # vazio vira '-'


def test_o_json_e_o_dado_tal_qual(con, capsys):
    cod, out, _ = _roda(con, capsys, 'get', 'chips', 'gpu0', '-o', 'json')
    assert cod == 0 and json.loads(out) == [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]


def test_apelido_do_recurso(con, capsys):
    assert _roda(con, capsys, 'get', 'chip')[0] == 0


def test_describe_mostra_chave_e_valor_e_as_opcoes_chegam(con, capsys):
    cod, out, _ = _roda(con, capsys, 'describe', 'chip', 'gpu0', '--detail')
    assert cod == 0 and 'backends:' in out and 'cuda, vulkan' in out and 'detail:' in out and 'True' in out


def test_o_que_vem_depois_do_traco_duplo_vai_inteiro(con, capsys):
    cod, out, _ = _roda(con, capsys, 'exec', 'chip', 'gpu0', '--timeout', '30', '-o', 'json', '--', 'python', 'x.py', '-o', 'y')
    assert cod == 0 and json.loads(out) == {'chip': 'gpu0', 'timeout': '30', 'command': ['python', 'x.py', '-o', 'y']}


def test_erro_diz_o_que_fazer_e_sai_com_2(con, capsys):
    cod, out, err = _roda(con, capsys, 'describe', 'chip')
    assert cod == 2 and 'error: missing chip name' in err and 'hint: list the names with: teste get chips' in err


def test_erro_em_json_vai_para_a_saida(con, capsys):
    cod, out, _ = _roda(con, capsys, 'describe', 'chip', '-o', 'json')
    assert cod == 2 and json.loads(out) == {'error': 'missing chip name', 'hint': 'list the names with: teste get chips'}


def test_comando_desconhecido_sugere_o_api_resources(con, capsys):
    cod, _, err = _roda(con, capsys, 'get', 'nada')
    assert cod == 2 and 'unknown command: get nada' in err and 'teste api-resources' in err


def test_api_resources_lista_verbos_e_recursos(con, capsys):
    cod, out, _ = _roda(con, capsys, 'api-resources', '-o', 'json')
    assert cod == 0 and {'verb': 'get', 'resource': 'chips', 'aliases': ['chip'], 'help': 'list the chips'} in json.loads(out)


def test_version_e_ajuda(con, capsys):
    assert json.loads(_roda(con, capsys, 'version', '-o', 'json')[1]) == {'name': 'teste', 'version': '1.2.3'}
    cod, out, _ = _roda(con, capsys, 'help')
    assert cod == 0 and 'test console' in out and 'get chips' in out and 'Usage:' in out
    assert _roda(con, capsys)[0] == 0                                              # sem nada: a ajuda


def test_formato_de_saida_desconhecido_e_erro(con, capsys):
    cod, _, err = _roda(con, capsys, 'get', 'chips', '-o', 'xml')
    assert cod == 2 and 'unknown output format: xml' in err and 'json' in err and 'table' in err


def test_falha_inesperada_vira_erro_com_o_tipo(con, capsys):
    @con.comando('get', 'quebra', 'sempre falha')
    def _q(nomes, opcoes, resto): raise ValueError('ruim')
    cod, out, _ = _roda(con, capsys, 'get', 'quebra', '-o', 'json')
    assert cod == 1 and json.loads(out)['error'] == 'ValueError: ruim'


@pytest.fixture
def con2():
    c = Console('prog', '1.0', 'test console')

    @c.comando('get', 'chips', 'list the chips', apelidos=('chip',), colunas=('id', 'type'),
               campos={'id': 'generic device id', 'type': 'cpu, gpu or npu', 'memory_gb': 'dedicated memory'})
    def _chips(nomes, opcoes, resto):
        return [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]

    @c.comando('describe', 'chip', 'one chip', campos={'id': 'generic device id', 'backends': 'cuda, openvino…'})
    def _d(nomes, opcoes, resto): return {'id': nomes[0]}
    return c


def test_tabela_mostra_as_colunas_padrao_e_o_wide_todas(con2, capsys):
    cod, out, _ = _roda(con2, capsys, 'get', 'chips')
    assert out.split('\n')[0].split() == ['ID', 'TYPE']
    cod, out, _ = _roda(con2, capsys, 'get', 'chips', '-o', 'wide')
    assert out.split('\n')[0].split() == ['ID', 'TYPE', 'MEMORY_GB']
    cod, out, _ = _roda(con2, capsys, 'get', 'chips', '-o', 'json')
    assert json.loads(out) == [{'id': 'gpu0', 'type': 'gpu', 'memory_gb': 8}]        # o json sempre traz tudo


def test_no_headers(con2, capsys):
    cod, out, _ = _roda(con2, capsys, 'get', 'chips', '--no-headers')
    assert out.strip().split() == ['gpu0', 'gpu']


def test_explain_lista_os_campos_do_recurso(con2, capsys):
    cod, out, _ = _roda(con2, capsys, 'explain', 'chips', '-o', 'json')
    assert cod == 0 and json.loads(out) == {'resource': 'chips', 'commands': ['get chips', 'describe chip'],
                                            'fields': {'id': 'generic device id', 'type': 'cpu, gpu or npu', 'memory_gb': 'dedicated memory',
                                                       'backends': 'cuda, openvino…'}}
    cod, out, _ = _roda(con2, capsys, 'explain', 'chip', '-o', 'json')                # o apelido e o singular também
    assert json.loads(out)['resource'] == 'chips'
    cod, _, err = _roda(con2, capsys, 'explain', 'nada')
    assert cod == 2 and 'prog api-resources' in err


def test_completion_powershell_e_bash(con2, capsys):
    cod, out, _ = _roda(con2, capsys, 'completion', 'powershell')
    assert cod == 0 and 'Register-ArgumentCompleter' in out and "'get'" in out and "'chips'" in out and 'prog' in out
    assert 'Tab completion' in out and 'completar' not in out          # a saída é inglês, inclusive o comentário
    cod, out, _ = _roda(con2, capsys, 'completion', 'bash')
    assert 'Tab completion' in out and 'completar' not in out
    assert cod == 0 and 'complete -F' in out and 'chips' in out
    cod, _, err = _roda(con2, capsys, 'completion', 'fish')
    assert cod == 2 and 'powershell' in err


def test_output_e_sempre_o_formato(con, capsys):
    """--output é só o formato (o arquivo onde gravar é --file); um caminho depois de --output é erro de formato"""
    assert _roda(con, capsys, 'get', 'chips', '--output', 'json')[1].lstrip().startswith('[')
    cod, _, err = _roda(con, capsys, 'get', 'chips', '--output', 'x/y.json')
    assert cod == 2 and 'unknown output format' in err


def test_lista_de_dicionarios_na_tabela_vira_nome_e_valor(con, capsys):
    @con.comando('get', 'itens', 'lista')
    def _i(nomes, opcoes, resto): return [{'id': 'a', 'backends': [{'name': 'cuda', 'index': 0}, {'name': 'ov', 'device': 'GPU.1'}]}]
    assert 'cuda:0, ov:GPU.1' in _roda(con, capsys, 'get', 'itens')[1]


def test_version_tambem_como_opcao(con, capsys):
    cod, out, _ = _roda(con, capsys, '--version', '-o', 'json')
    assert cod == 0 and json.loads(out) == {'name': 'teste', 'version': '1.2.3'}


def test_help_depois_do_comando_mostra_a_ajuda_dele_sem_rodar(con, capsys):
    cod, out, _ = _roda(con, capsys, 'get', 'chips', '--help')
    assert cod == 0 and 'list the chips' in out and 'gpu0' not in out


def test_opcao_com_igual(con, capsys):
    cod, out, _ = _roda(con, capsys, 'exec', 'chip', 'gpu0', '--timeout=30', '-o', 'json', '--', 'x')
    assert cod == 0 and json.loads(out)['timeout'] == '30'


def test_opcao_desconhecida_e_erro_quando_o_comando_declara_as_dele(con, capsys):
    """um erro de digitação numa opção (--timout) passava calado e o comando rodava sem ela"""
    cod, _, err = _roda(con, capsys, 'exec', 'chip', 'gpu0', '--timout', '30')
    assert cod == 2 and '--timout' in err and '--timeout' in err
    cod, _, _ = _roda(con, capsys, 'get', 'chips', '--qualquer')      # sem opções declaradas: aceita, como antes
    assert cod == 0


def test_o_autocompletar_vale_para_o_nome_e_os_apelidos(capsys):
    """o comando curto (hw) completa igual ao nome completo; se o curto colidir na máquina, o completo continua"""
    c = Console('teste-completo', '1.0', 'x', apelidos=('tc',))
    c.comando('get', 'chips', 'list')(lambda n, o, r: [])
    ps, sh = c.completar('powershell'), c.completar('bash')
    assert "-CommandName 'teste-completo', 'tc'" in ps
    assert sh.rstrip().endswith('complete -F _teste_completo teste-completo tc')
