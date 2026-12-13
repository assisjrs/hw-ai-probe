"""O repositório explica o código e as decisões, sem expor conversas (com pessoas, assistentes ou outras ferramentas) e sem
depender dos projetos que usam a lib. Vale para todos os arquivos versionados de texto e para as mensagens de commit. Só
marcadores de alta precisão: datas, números e palavras técnicas comuns não são checados (o porquê de uma decisão mora nos ADRs
de docs/adr, com data e contexto)."""
import os, re, subprocess

RAIZ = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
TEXTO = ('.py', '.md', '.toml', '.yml', '.yaml', '.json', '.txt', '.cfg', '.ini', '.ps1', '.sh', '.gitignore', '.gitattributes')
# atribuição a uma pessoa da conversa e revisões por agente (os nomes de assistentes e modelos ficam de fora: são também nomes
# técnicos de APIs e codecs); "dono" fica de fora (o processo dono é termo técnico)
CONVERSA = re.compile(r'\b(?:o|do|ao|pelo|pela) (?:autor|mantenedor)\b(?!\s+(?:da|do|de)\s+(?:obra|pacote|software))|'
                      r'\bpedido do autor\b|\ba pedido d[oa]\b|\boutra IA\b|\brevisor(?:es)?\b|\breviewers?\b|'
                      r'\bthe maintainer\b|\bcoordenador\b|\bnossa conversa\b|\bna conversa\b|\bcombinado com\b', re.I)
# a lib é independente: quem a baixa não precisa saber dos programas que a usam
OUTROS_PROJETOS = re.compile(r'\belo-video\b|\bgrade-ia\b|\belo-grade\b|-m grade\b|\bgrade/|\bcanal youtube\b', re.I)


def _git(*args):
    """a saída do git; fora de um clone (um zip baixado, git ausente) o teste pula com o motivo, em vez de passar sem conferir"""
    import pytest
    r = subprocess.run(['git', '-C', RAIZ, *args], capture_output=True, text=True, encoding='utf-8')
    if r.returncode != 0: pytest.skip(f'sem git aqui: {r.stderr.strip()[:80]}')
    return r.stdout


def arquivos_de_texto():
    for a in filter(None, _git('ls-files', '-co', '--exclude-standard').split('\n')):
        if a.endswith(TEXTO) or '.' not in os.path.basename(a): yield a


def procurar(padrao, pular=()):
    out = []
    for a in arquivos_de_texto():
        if a in pular: continue
        for i, linha in enumerate(open(os.path.join(RAIZ, a), encoding='utf-8', errors='replace'), 1):
            out += [f'{a}:{i}: {m.group(0)!r}' for m in padrao.finditer(linha)]
    return out


def mensagens_de_commit():
    return '\n'.join(l for l in _git('log', '--format=%B').splitlines() if not l.lower().startswith('co-authored-by:'))


def test_nenhuma_conversa_nos_arquivos():
    achados = procurar(CONVERSA, pular={'testes/guardas/test_sem_conversa.py'})
    assert not achados, f'{len(achados)} trecho(s) com conversa:\n' + '\n'.join(achados[:40])


def test_nenhuma_conversa_nas_mensagens_de_commit():
    achados = [m.group(0) for m in CONVERSA.finditer(mensagens_de_commit())]
    assert not achados, achados[:20]


def test_a_lib_nao_cita_os_projetos_que_a_usam():
    achados = procurar(OUTROS_PROJETOS, pular={'testes/guardas/test_sem_conversa.py'})
    assert not achados, f'{len(achados)} menção(ões) a outros projetos:\n' + '\n'.join(achados[:40])


def test_os_marcadores_pegam_e_deixam_passar():
    pega = ['como o autor pediu', 'pedido do autor', 'a outra IA achou', 'o revisor disse', 'the reviewer found a bug',
            'the maintainer agreed', 'o mantenedor quis', 'na conversa de ontem', 'como combinado com ele', 'a pedido do usuário']
    passa = ['o autor da obra (crédito)', 'veja o CLAUDE.md', 'revisão do PCI', '4/4', '2026-12-12', 'medido com CUDA e OpenVINO',
             'o modelo Wan 2.1', 'o dono do processo', 'o dono do arquivo', 'áudio em Opus', 'a API do Gemini', 'grade de tamanhos',
             'the package maintainer field']
    assert all(CONVERSA.search(t) for t in pega), [t for t in pega if not CONVERSA.search(t)]
    assert not any(CONVERSA.search(t) for t in passa), [t for t in passa if CONVERSA.search(t)]
    assert OUTROS_PROJETOS.search('python -m grade describe machine') and OUTROS_PROJETOS.search('a pasta elo-video')
    assert not OUTROS_PROJETOS.search('a grade de tamanhos da banda')


def test_sem_git_a_guarda_avisa_em_vez_de_passar_vazia(monkeypatch):
    """fora de um clone (um zip baixado, git ausente) a lista de arquivos vem vazia: a guarda pula com o motivo, não passa calada"""
    import pytest
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(a, 128, '', 'not a git repository'))
    with pytest.raises(pytest.skip.Exception): list(arquivos_de_texto())
