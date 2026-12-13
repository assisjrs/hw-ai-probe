"""O CI no GitHub roda a suíte nos dois sistemas oficiais (Windows e Linux) e na versão mínima do
Python que o pyproject promete — a prova que esta máquina não dá (não tem Python 3.10 nem Linux)."""
import os
import re

RAIZ = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def test_o_ci_roda_nos_sistemas_oficiais_e_no_python_minimo():
    ci = open(os.path.join(RAIZ, '.github', 'workflows', 'testes.yml'), encoding='utf-8').read()
    minimo = re.search(r'requires-python\s*=\s*">=(\d+\.\d+)"', open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()).group(1)
    assert 'windows-latest' in ci and 'ubuntu-latest' in ci
    assert f"'{minimo}'" in ci and 'pytest testes' in ci


def test_a_publicacao_sai_de_uma_release_do_github_depois_dos_testes():
    """a publicação no PyPI fica desligada até o repositório ser público: só roda quando uma Release do GitHub é publicada e a
    variável do repositório PUBLICAR_PYPI vale 'true', depois de a suíte passar; a versão do pacote vem da etiqueta da release
    (formato vX.Y.Z ou vX.Y.ZrcN, conferido); pré-lançamento vai para o TestPyPI; sem senha nem token guardado"""
    pub = open(os.path.join(RAIZ, '.github', 'workflows', 'publicar.yml'), encoding='utf-8').read()
    gatilho = re.search(r'^on:\s*\n((?:[ \t]+.*\n)+)', pub, re.M).group(1)
    assert 'release:' in gatilho and 'published' in gatilho and 'push' not in gatilho and 'pull_request' not in gatilho
    assert "vars.PUBLICAR_PYPI == 'true'" in pub and 'uses: ./.github/workflows/testes.yml' in pub
    assert 'github.event.release.tag_name' in pub and 'github.event.release.prerelease' in pub
    assert r'^v[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?$' in pub                  # a1, b1 ou dev não passam
    assert 'id-token: write' in pub and 'secrets.' not in pub and 'password' not in pub and 'test.pypi.org' in pub
    assert 'workflow_call' in open(os.path.join(RAIZ, '.github', 'workflows', 'testes.yml'), encoding='utf-8').read()


def test_o_ci_confere_o_pacote_construido_e_instalado_fora_do_repositorio():
    """um job constrói o pacote, confere os metadados (twine check) e instala a roda num venv fora da pasta do repositório, rodando
    os dois comandos de outro diretório: pega arquivo de dados ou script que o pyproject esqueceu de empacotar, que a suíte (rodando
    sobre os fontes) não vê"""
    ci = open(os.path.join(RAIZ, '.github', 'workflows', 'testes.yml'), encoding='utf-8').read()
    assert re.search(r'^  pacote:', ci, re.M) and 'python -m build' in ci and 'twine check dist/*' in ci
    assert 'python -m pip install build twine' in ci and "'3.13'" in ci
    assert 'venv' in ci and 'dist/*.whl' in ci and 'pip install -e' not in ci          # a roda, não o editável
    assert '/hw-ai-probe" version' in ci and '/hw" version' in ci and '/hw-ai-probe" api-resources -o json' in ci   # os dois comandos do venv
    for arquivo in ('contrato.json', '_medir_openvino.py', '_medir_cuda.py'): assert arquivo in ci
    assert 'RUNNER_TEMP' in ci                                                         # o venv e a execução ficam fora do repositório
