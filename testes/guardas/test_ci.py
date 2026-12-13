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
    """publicar no PyPI não tem volta: só uma Release do GitHub publicada dispara, só com a variável PUBLICAR_PYPI ligada (desligada
    até o repositório ser público), só depois de a suíte passar, e sem senha nem token guardado (Trusted Publishing)"""
    pub = open(os.path.join(RAIZ, '.github', 'workflows', 'publicar.yml'), encoding='utf-8').read()
    gatilho = re.search(r'^on:\s*\n((?:[ \t]+.*\n)+)', pub, re.M).group(1)
    assert 'release:' in gatilho and 'push' not in gatilho and 'pull_request' not in gatilho
    assert "vars.PUBLICAR_PYPI == 'true'" in pub and 'uses: ./.github/workflows/testes.yml' in pub
    assert 'secrets.' not in pub and 'password' not in pub
