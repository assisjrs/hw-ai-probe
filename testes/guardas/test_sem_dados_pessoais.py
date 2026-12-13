"""Nenhum dado pessoal no que vai para o repositório: arquivos versionados e mensagens de commit. Os nomes a procurar vêm do
próprio ambiente, para o teste não conter nenhum nome: o nome configurado no git (user.name), o usuário e o nome do computador, e nomes
extras em HW_AI_PROBE_NOMES_PRIVADOS (separados por vírgula). Busca por palavra inteira, sem diferenciar maiúsculas. Além dos
nomes, padrões fixos: e-mail e pasta de usuário."""
import json, os, re, subprocess

RAIZ = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
PLACEHOLDERS = {'fulano', 'usuario', 'user', 'runner', 'public', 'default', 'teste', 'example'}
# palavras comuns que podem ser o nome de um computador ou usuário sem identificar ninguém (e que aparecem no texto da lib)
COMUNS = {'admin', 'administrator', 'desktop', 'laptop', 'notebook', 'workstation', 'server', 'linux', 'windows', 'ubuntu', 'debian',
          'fedora', 'intel', 'nvidia', 'amd', 'home', 'code', 'build', 'test', 'local', 'localhost'}
EMAIL = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')
EMAIL_ACEITO = re.compile(r'@(?:users\.noreply\.github\.com|anthropic\.com|example\.(?:com|org))$')
PASTA_DE_USUARIO = re.compile(r'(?:[A-Za-z]:[\\/]Users|/mnt/[a-z]/Users|/home|/Users)[\\/]([A-Za-z0-9][A-Za-z0-9._-]*)')
# tokens e chaves com formato conhecido (GitHub, PyPI, AWS, chave privada)
SEGREDO = re.compile(r'\bghp_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{40,}|\bpypi-[A-Za-z0-9_-]{40,}|\bAKIA[0-9A-Z]{16}\b|'
                     r'-----BEGIN (?:RSA |OPENSSH |EC |)PRIVATE KEY-----')


def _git(*args):
    """a saída do git; fora de um clone o teste pula com o motivo, em vez de passar sem conferir"""
    import pytest
    r = subprocess.run(['git', '-C', RAIZ, *args], capture_output=True, text=True, encoding='utf-8')
    if r.returncode != 0: pytest.skip(f'sem git aqui: {r.stderr.strip()[:80]}')
    return r.stdout


def nomes_privados():
    """as partes do user.name do git, o usuário, o nome do computador e os extras de HW_AI_PROBE_NOMES_PRIVADOS"""
    r = subprocess.run(['git', '-C', RAIZ, 'config', 'user.name'], capture_output=True, text=True, encoding='utf-8')
    nomes = r.stdout.split() if r.returncode == 0 else []              # sem user.name (no CI) a guarda segue com os outros nomes
    nomes += [os.environ.get(k) for k in ('USERNAME', 'USER', 'COMPUTERNAME', 'HOSTNAME')]
    nomes += (os.environ.get('HW_AI_PROBE_NOMES_PRIVADOS') or '').split(',')
    return sorted({n.strip() for n in nomes if n and len(n.strip()) >= 3 and n.strip().lower() not in PLACEHOLDERS | COMUNS})


# onde a autoria mora, como nos projetos abertos: a linha de copyright do LICENSE e as linhas authors/maintainers do pyproject
AUTORIA = {'LICENSE': re.compile(r'^Copyright\b.*$', re.M), 'pyproject.toml': re.compile(r'^(?:authors|maintainers)\s*=.*$', re.M)}


def achados(raiz, nomes):
    if not nomes: return []
    # palavra inteira: um nome curto (dev, max, win) não pode reprovar device, maximum ou windows
    padrao = re.compile(r'(?<![A-Za-z0-9])(' + '|'.join(re.escape(n) for n in nomes) + r')(?![A-Za-z0-9])', re.I)
    arqs = subprocess.run(['git', '-C', raiz, 'ls-files', '-co', '--exclude-standard'], capture_output=True, text=True, encoding='utf-8').stdout.split('\n')
    out = []
    for a in filter(None, arqs):
        try: s = open(os.path.join(raiz, a), encoding='utf-8', errors='replace').read()
        except OSError: continue
        if a in AUTORIA: s = AUTORIA[a].sub('', s)                      # a atribuição de autoria, deliberada, não conta
        n = len(padrao.findall(s))
        if n: out.append(f'{a} ({n})')
    return out


def test_nenhum_nome_privado_no_repositorio():
    a = achados(RAIZ, nomes_privados())
    assert not a, f'{len(a)} arquivo(s) com dado pessoal:\n' + '\n'.join(a[:30])


def mensagens_de_commit():
    """o texto das mensagens de commit do ramo atual, sem as linhas de coautoria (atribuição técnica do commit)"""
    return '\n'.join(l for l in _git('log', '--format=%B').splitlines() if not l.lower().startswith('co-authored-by:'))


def test_nenhum_nome_privado_nas_mensagens_de_commit():
    nomes = nomes_privados()
    if not nomes: return
    padrao = re.compile(r'(?<![A-Za-z0-9])(' + '|'.join(re.escape(n) for n in nomes) + r')(?![A-Za-z0-9])', re.I)
    assert not padrao.findall(mensagens_de_commit())


def segredos(texto):
    """tokens e chaves com formato conhecido no texto"""
    return [m.group(0) for m in SEGREDO.finditer(texto)]


def padroes_fixos(texto):
    """e-mails (fora os técnicos: noreply do GitHub, exemplos) e pastas de usuário de verdade (fora os nomes de exemplo)"""
    out = [e for e in EMAIL.findall(texto) if not EMAIL_ACEITO.search(e)]
    out += [m.group(0) for m in PASTA_DE_USUARIO.finditer(texto) if m.group(1).lower() not in PLACEHOLDERS and m.group(1) != '~']
    return out


def test_nenhum_email_nem_pasta_de_usuario():
    achados_ = []
    for a in filter(None, _git('ls-files', '-co', '--exclude-standard').split('\n')):
        try: texto = open(os.path.join(RAIZ, a), encoding='utf-8', errors='replace').read()
        except OSError: continue
        achados_ += [f'{a}: {x}' for x in padroes_fixos(texto)]
    achados_ += [f'commit: {x}' for x in padroes_fixos(mensagens_de_commit())]
    assert not achados_, '\n'.join(achados_[:30])


def test_os_padroes_fixos_pegam_e_deixam_passar():
    email, win, nix = 'alguem' + '@exemplo.com.br', 'C:/Users/' + 'maria', '/home/' + 'joao'   # montados: o arquivo não os contém
    assert padroes_fixos(f'mande para {email}') == [email]
    assert padroes_fixos(f'{win}/x e {nix}/y') == [win, nix]
    assert padroes_fixos('noreply@users.noreply.github.com, C:/Users/Public, /home/runner, ~/x') == []


def test_a_autoria_mora_so_no_license_e_no_pyproject(tmp_path):
    """a autoria é atribuição pública e deliberada, como nos projetos abertos: o nome pode estar na linha de copyright do
    LICENSE e nas linhas authors/maintainers do pyproject.toml; em qualquer outro lugar (código, documentação, dados, a descrição do
    pacote) continua sendo vazamento"""
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'LICENSE').write_text('MIT License\n\nCopyright (c) 2026 Fulano de Tal and the x contributors\n', encoding='utf-8')
    (tmp_path / 'pyproject.toml').write_text('authors = [{name = "Fulano de Tal"}]\nmaintainers = [{name = "Fulano de Tal"}]\n'
                                             'description = "feito pelo Fulano"\n', encoding='utf-8')
    (tmp_path / 'README.md').write_text('mantido pelo Fulano', encoding='utf-8')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '-A'], check=True)
    assert achados(str(tmp_path), ['Fulano']) == ['README.md (1)', 'pyproject.toml (1)']


def test_o_proprio_teste_pega_os_casos(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'a.md').write_text('o Fulano pediu; /home/fulano/x', encoding='utf-8')
    (tmp_path / 'b.md').write_text('o @fulano conta; fulanot, fulano2 e fulanos não', encoding='utf-8')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '-A'], check=True)
    assert achados(str(tmp_path), ['Fulano']) == ['a.md (2)', 'b.md (1)']


def test_um_nome_curto_nao_pega_palavra_comum(tmp_path):
    """um usuário ou computador chamado dev, max ou win não pode reprovar 'device', 'maximum' ou 'windows'"""
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'a.md').write_text('device maximum windows developer', encoding='utf-8')
    subprocess.run(['git', '-C', str(tmp_path), 'add', '-A'], check=True)
    assert achados(str(tmp_path), ['dev', 'max', 'win']) == []


def _projeto():
    """a seção [project] do pyproject.toml: pelo tomllib (3.11+) ou, no Python 3.10, pelos campos de texto e de tabela em linha"""
    import re
    caminho = os.path.join(RAIZ, 'pyproject.toml')
    try:
        import tomllib
        return tomllib.load(open(caminho, 'rb'))['project']
    except ImportError:
        texto = open(caminho, encoding='utf-8').read(); secao = re.search(r'^\[project\]\s*$(.*?)(?=^\[)', texto, re.M | re.S).group(1)
        out = {k: v for k, v in re.findall(r'^(\w[\w-]*)\s*=\s*"([^"]*)"', secao, re.M)}
        out.update({k: dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', v)) for k, v in re.findall(r'^(\w[\w-]*)\s*=\s*\{([^}]*)\}', secao, re.M)})
        return out


def test_os_metadados_do_pacote_saem_em_ingles():
    """a descrição do pyproject.toml aparece fora (pip, GitHub): artefato externo em inglês"""
    import re
    meta = _projeto()
    assert not re.search(r'[ãçéêíóôõú]|\b(de|do|da|que|em|sem|com)\b', meta['description'], re.I), meta['description']


def test_licenca_propria_e_de_terceiros():
    """LICENSE (MIT) e THIRD_PARTY_NOTICES.md com o que a lib usa de terceiros; o git guarda os dois"""
    lic = open(os.path.join(RAIZ, 'LICENSE'), encoding='utf-8').read()
    assert lic.startswith('MIT License') and 'Permission is hereby granted, free of charge' in lic
    meta = _projeto()
    assert meta['license'] == 'MIT' and meta['readme'] == 'README.md'
    terceiros = open(os.path.join(RAIZ, 'THIRD_PARTY_NOTICES.md'), encoding='utf-8').read()
    for nome in ('OpenVINO', 'ONNX Runtime', 'NumPy', 'nvidia-smi', 'Vulkan', 'ROCm', 'pytest'):
        assert nome in terceiros, nome
    ignorados = subprocess.run(['git', 'check-ignore', 'LICENSE', 'THIRD_PARTY_NOTICES.md'], cwd=RAIZ, capture_output=True, text=True).stdout.split()
    assert ignorados == []


def test_readme_em_duas_partes_e_so_em_portugues():
    """o README tem a parte para pessoas (o que é, para quem, instalar, usar, pastas, testes, montar, implantar) e a
    parte para agentes de IA (recursos com -o json, esquemas, erros, limites); só pt-BR por ora (README.md: o GitHub mostra na capa)"""
    leiame = open(os.path.join(RAIZ, 'README.md'), encoding='utf-8').read()
    for secao in ('## Parte 1 — para pessoas', '### O que é', '### Para quem', '### Instalar', '### Usar', '### Estrutura das pastas',
                  '### Testes', '### Montar o pacote', '### Implantar', '### Licença',
                  '## Parte 2 — para agentes de IA', '### Descobrir', '### Recursos', '### Esquemas', '### Erros', '### Limites'):
        assert secao in leiame, secao


def test_a_skill_se_basta_e_aponta_para_a_parte_2():
    """a skill carrega sozinha, então traz o quando usar, o fluxo e as regras, e diz
    que a ferramenta se documenta (api-resources, explain); a parte 2 do README é o aprofundamento"""
    skill = open(os.path.join(RAIZ, 'SKILL.md'), encoding='utf-8').read()
    for item in ('## When to use', 'api-resources -o json', 'explain', 'README.md', 'Part 2', '-o json', 'hint'):
        assert item in skill, item


def test_ha_instrucoes_para_outras_ias():
    """AGENTS.md e CLAUDE.md dão a qualquer agente as regras de engenharia, arquitetura e produto; o CLAUDE.md
    puxa o AGENTS.md (uma fonte só) e o git guarda os dois"""
    agents = open(os.path.join(RAIZ, 'AGENTS.md'), encoding='utf-8').read()
    for regra in ('measures, it does not decide', 'standard library', 'TDD', 'UTC', '-o json', 'self-check', 'Recycle Bin', 'kill',
                  '## Command style', 'api-resources', 'explain', '--no-headers', 'apelidos', 'campos', 'completion',   # o estilo dos comandos
                  '## Non-negotiables', 'SOLID', 'DRY', 'verb-resource command line',
                  'docs/adr', 'CHANGELOG.md'):                                    # TDD, SOLID e DRY no topo
        assert regra in agents, regra
    assert '@AGENTS.md' in open(os.path.join(RAIZ, 'CLAUDE.md'), encoding='utf-8').read()
    ignorados = subprocess.run(['git', 'check-ignore', 'AGENTS.md', 'CLAUDE.md'], cwd=RAIZ, capture_output=True, text=True).stdout.split()
    assert ignorados == []


def test_codigo_e_testes_rodam_no_python_minimo():
    """o pyproject pede Python >= 3.10, mas uma guarda importava tomllib (3.11+). Todo .py do pacote e dos
    testes compila com a gramática do Python mínimo e não usa nome que só existe depois dele, a não ser dentro de um try (com
    alternativa). Não substitui rodar no 3.10 de verdade (o CI roda no mínimo): o parser novo aceita coisas que o 3.10 não aceitaria"""
    import ast, re
    minimo = tuple(int(x) for x in re.search(r'requires-python\s*=\s*">=(\d+)\.(\d+)"', open(os.path.join(RAIZ, 'pyproject.toml'),
                                                                                              encoding='utf-8').read()).groups())
    novos = {'tomllib', 'ExceptionGroup', 'BaseExceptionGroup', 'StrEnum', 'TaskGroup', 'Self', 'LiteralString', 'Never', 'TypeVarTuple',
             'assert_never', 'reveal_type', 'UTC', 'override', 'batched'}          # nomes da biblioteca padrão que nasceram depois do 3.10
    problemas = []
    for pasta in ('hw_ai_probe', 'testes'):
        for raiz, _, arqs in os.walk(os.path.join(RAIZ, pasta)):
            for a in arqs:
                if not a.endswith('.py'): continue
                caminho = os.path.join(raiz, a); fonte = open(caminho, encoding='utf-8').read()
                try: arvore = ast.parse(fonte, feature_version=minimo)
                except SyntaxError as e: problemas.append(f'{caminho}: syntax newer than {minimo}: {e}'); continue
                protegidos = {id(n) for t in ast.walk(arvore) if isinstance(t, ast.Try) for b in t.body for n in ast.walk(b)}
                for no in ast.walk(arvore):
                    if id(no) in protegidos: continue
                    if isinstance(no, ast.Import): nomes = [x.name.split('.')[0] for x in no.names]
                    elif isinstance(no, ast.ImportFrom): nomes = [(no.module or '').split('.')[0]] + [x.name for x in no.names]
                    elif isinstance(no, ast.Attribute): nomes = [no.attr]
                    else: continue
                    if set(nomes) & novos: problemas.append(f'{caminho}:{no.lineno}: uses {sorted(set(nomes) & novos)} (newer than Python {minimo})')
    assert not problemas, problemas



def test_avisos_de_terceiros_tem_o_que_a_medida_de_ia_usa():
    """os avisos de terceiros listam todo runtime e toda API que a lib usa, inclusive o PyTorch (a medida da NVIDIA) e a API do
    driver da NVIDIA (os TOPS declarados)"""
    terceiros = open(os.path.join(RAIZ, 'THIRD_PARTY_NOTICES.md'), encoding='utf-8').read()
    for nome in ('PyTorch', 'CUDA driver API'):
        assert nome in terceiros, nome


def test_a_versao_do_pacote_e_uma_so():
    """a versão mora só no VERSAO do código: o pyproject a lê de lá (dynamic) e não tem número próprio, que já ficou atrás do
    código uma vez; __version__ é o mesmo valor, a convenção do Python"""
    import re
    import hw_ai_probe
    texto = open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()
    projeto = texto.split('[project]')[1].split('\n[')[0]
    assert not re.search(r'^version\s*=', projeto, re.M)                    # na seção [project], nenhum número fixo
    assert re.search(r'^dynamic\s*=\s*\["version"\]', texto, re.M)
    assert re.search(r'^version\s*=\s*\{attr\s*=\s*"hw_ai_probe\.VERSAO"\}', texto.split('[tool.setuptools.dynamic]')[1], re.M)
    assert hw_ai_probe.__version__ == hw_ai_probe.VERSAO and re.fullmatch(r'\d+\.\d+\.\d+(rc\d+)?', hw_ai_probe.VERSAO)


def test_os_metadados_do_pacote_estao_completos():
    """a página do PyPI mostra licença (com os avisos de terceiros), autores sem nome de pessoa, classificações e os endereços do
    repositório"""
    texto = open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()
    for trecho in ('license = "MIT"', 'license-files = ["LICENSE", "THIRD_PARTY_NOTICES.md"]', 'authors = [{name = ', 'maintainers = [{name = ',
                   'keywords = [', 'classifiers = [', '"Operating System :: Microsoft :: Windows"', '"Operating System :: POSIX :: Linux"',
                   '[project.urls]', 'https://github.com/assisjrs/hw-ai-probe', 'setuptools>=77'):
        assert trecho in texto, trecho
    assert 'License :: OSI Approved' not in texto                          # com o license da PEP 639 o classificador de licença é erro


PONTEIROS = ('CLAUDE.md', 'GEMINI.md', '.github/copilot-instructions.md')


def test_cada_ferramenta_de_ia_acha_o_agents_md():
    """o AGENTS.md é a fonte única das regras; as ferramentas que procuram um arquivo próprio (Claude Code, Gemini CLI, GitHub
    Copilot) têm um ponteiro curto para ele, versionado, sem regra própria que possa divergir"""
    for nome in PONTEIROS:
        caminho = os.path.join(RAIZ, nome)
        assert os.path.exists(caminho), f'falta {nome}'
        texto = open(caminho, encoding='utf-8').read()
        assert 'AGENTS.md' in texto, f'{nome} não aponta para o AGENTS.md'
        assert len(texto.splitlines()) <= 8, f'{nome} tem regra própria: as regras moram no AGENTS.md'
    ignorados = subprocess.run(['git', '-C', RAIZ, 'check-ignore', *PONTEIROS], capture_output=True, text=True).stdout.split()
    assert not ignorados, f'ignorados pelo git: {ignorados}'


def test_os_comandos_sao_o_nome_completo_e_o_apelido_curto():
    """hw-ai-probe é o nome único (documentação, scripts, agentes); hw é o apelido para o dia a dia; os dois chamam o mesmo console"""
    scripts = _projeto().get('scripts') or {}
    if not scripts:                                                       # o Python 3.10 lê o pyproject sem o tomllib
        texto = open(os.path.join(RAIZ, 'pyproject.toml'), encoding='utf-8').read()
        secao = re.search(r'^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)', texto, re.M | re.S).group(1)
        scripts = dict(re.findall(r'^([\w-]+)\s*=\s*"([^"]+)"', secao, re.M))
    assert scripts == {'hw-ai-probe': 'hw_ai_probe.__main__:main', 'hw': 'hw_ai_probe.__main__:main'}


def test_sem_user_name_no_git_a_guarda_nao_pula(monkeypatch):
    """no CI não há git config user.name: o git sai com código 1 e a guarda pulava inteira; ela segue com os outros nomes"""
    import subprocess as sp
    real = sp.run
    def falso(cmd, *a, **k):
        if 'config' in cmd: return sp.CompletedProcess(cmd, 1, '', '')
        return real(cmd, *a, **k)
    monkeypatch.setattr(sp, 'run', falso); monkeypatch.setenv('USERNAME', 'zequinha'); monkeypatch.delenv('USER', raising=False)
    assert 'zequinha' in nomes_privados()


def test_palavras_comuns_nao_viram_nome_privado(monkeypatch):
    """um computador chamado desktop ou linux, ou um usuário chamado admin, reprovaria a guarda sem vazamento nenhum"""
    for comum in ('desktop', 'linux', 'Windows', 'admin', 'runner', 'workstation'):
        monkeypatch.setenv('COMPUTERNAME', comum)
        assert comum.lower() not in [n.lower() for n in nomes_privados()]


def test_caminho_do_wsl_e_tokens_tambem_contam():
    wsl = '/mnt/c/Users/' + 'maria'
    token = 'ghp' + '_' + 'a1B2' * 9                                      # montado: o arquivo não contém um token
    assert padroes_fixos(f'veja {wsl}/x') == [wsl]
    assert segredos(f'TOKEN={token}') == [token]
    assert segredos('a chave fica no gerenciador de senhas') == []


def test_nenhum_segredo_no_repositorio():
    achados_ = []
    for a in filter(None, _git('ls-files', '-co', '--exclude-standard').split('\n')):
        try: texto = open(os.path.join(RAIZ, a), encoding='utf-8', errors='replace').read()
        except OSError: continue
        achados_ += [f'{a}: {x[:12]}…' for x in segredos(texto)]
    assert not achados_, '\n'.join(achados_[:20])
