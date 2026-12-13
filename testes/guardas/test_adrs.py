"""Os ADRs (docs/adr) guardam o porquê das decisões: contexto, decisão, alternativas, consequências e a evidência medida, com
data. Este teste confere só o que outra coisa usa: numeração única, título com o número, status e data válidos, o índice com o
mesmo status e toda referência ADR-NNNN (no código, nos testes e nos documentos) apontando para um ADR que existe. As seções
de texto seguem o modelo (0000-modelo.md) e ficam na revisão."""
import datetime, os, re, subprocess

RAIZ = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
PASTA = os.path.join(RAIZ, 'docs', 'adr')
NOME = re.compile(r'^(\d{4})-[a-z0-9-]+\.md$')
STATUS = re.compile(r'^## Status\s*\n+(Proposto|Aceito|Obsoleto|Substituído por ADR-(\d{4}))\s*$', re.M)
DATA = re.compile(r'^Data: \d{4}-\d{2}-\d{2}\s*$', re.M)
REFERENCIA = re.compile(r'\bADR-(\d{4})\b')


def repetidos(nomes):
    """números usados por mais de um arquivo (o dicionário de adrs() guardaria só um deles, e o outro sumiria das verificações)"""
    nums = [NOME.match(n).group(1) for n in nomes if NOME.match(n)]
    return sorted({n for n in nums if nums.count(n) > 1})


def adrs():
    return {NOME.match(n).group(1): n for n in sorted(os.listdir(PASTA)) if NOME.match(n) and n[:4] != '0000'}


def test_cada_numero_de_adr_e_de_um_arquivo_so():
    assert repetidos(['0007-a.md', '0007-b.md', '0008-c.md', 'README.md']) == ['0007']
    assert not repetidos(os.listdir(PASTA)), f'número repetido: {repetidos(os.listdir(PASTA))}'



def test_ha_adrs_e_um_indice():
    assert os.path.isdir(PASTA) and adrs(), 'docs/adr sem ADRs'
    indice = open(os.path.join(PASTA, 'README.md'), encoding='utf-8').read()
    faltam = [n for n in adrs().values() if n not in indice]
    assert not faltam, f'fora do índice: {faltam}'
    for num, nome in adrs().items():                                       # o status do índice é o do ADR
        st = STATUS.search(open(os.path.join(PASTA, nome), encoding='utf-8').read())
        linha = next((l for l in indice.splitlines() if nome in l), '')
        assert st and st.group(1) in linha, f'{nome}: o índice diz outro status'


def test_cada_adr_tem_a_forma_certa():
    erros = []
    for num, nome in adrs().items():
        texto = open(os.path.join(PASTA, nome), encoding='utf-8').read()
        if not texto.startswith(f'# ADR-{num}: '): erros.append(f'{nome}: o título começa com "# ADR-{num}: "')
        data = DATA.search(texto)
        if not data: erros.append(f'{nome}: falta "Data: AAAA-MM-DD"')
        else:
            try: datetime.date.fromisoformat(data.group(0).split(':', 1)[1].strip())
            except ValueError: erros.append(f'{nome}: data inválida')
        st = STATUS.search(texto)
        if not st: erros.append(f'{nome}: status inválido')
        elif st.group(2) and st.group(2) not in adrs(): erros.append(f'{nome}: substituído por um ADR que não existe')
    assert not erros, '\n'.join(erros)


def test_toda_referencia_a_um_adr_existe():
    existentes = set(adrs())
    arqs = subprocess.run(['git', '-C', RAIZ, 'ls-files', '-co', '--exclude-standard'], capture_output=True, text=True, encoding='utf-8').stdout.split('\n')
    quebradas = []
    for a in filter(None, arqs):
        if not a.endswith(('.py', '.md', '.toml', '.json', '.yml')): continue
        texto = open(os.path.join(RAIZ, a), encoding='utf-8', errors='replace').read()
        quebradas += [f'{a}: ADR-{n}' for n in REFERENCIA.findall(texto) if n not in existentes and n != '0000']
    assert not quebradas, '\n'.join(quebradas)
