"""The ADRs (docs/adr) record why decisions were made: context, decision, alternatives, consequences and the measured evidence, with
a date. This test checks only what something else relies on: unique numbering, title with the number, valid status and date, the index with the
same status and every ADR-NNNN reference (in code, tests and documents) pointing to an ADR that exists. The text sections
follow the template (0000-modelo.md) and are left to review."""
import datetime, os, re, subprocess

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
FOLDER = os.path.join(ROOT, 'docs', 'adr')
NAME = re.compile(r'^(\d{4})-[a-z0-9-]+\.md$')
STATUS = re.compile(r'^## Status\s*\n+(Proposto|Aceito|Obsoleto|Substituído por ADR-(\d{4}))\s*$', re.M)
DATA = re.compile(r'^Data: \d{4}-\d{2}-\d{2}\s*$', re.M)
REFERENCE = re.compile(r'\bADR-(\d{4})\b')


def repeated(names):
    """numbers used by more than one file (the dictionary of adrs() would keep only one of them, and the other would drop out of the checks)"""
    nums = [NAME.match(n).group(1) for n in names if NAME.match(n)]
    return sorted({n for n in nums if nums.count(n) > 1})


def adrs():
    return {NAME.match(n).group(1): n for n in sorted(os.listdir(FOLDER)) if NAME.match(n) and n[:4] != '0000'}


def test_each_adr_number_belongs_to_a_single_file():
    assert repeated(['0007-a.md', '0007-b.md', '0008-c.md', 'README.md']) == ['0007']
    assert not repeated(os.listdir(FOLDER)), f'repeated number: {repeated(os.listdir(FOLDER))}'



def test_there_are_adrs_and_an_index():
    assert os.path.isdir(FOLDER) and adrs(), 'docs/adr without ADRs'
    index = open(os.path.join(FOLDER, 'README.md'), encoding='utf-8').read()
    missing_ids = [n for n in adrs().values() if n not in index]
    assert not missing_ids, f'missing from the index: {missing_ids}'
    for num, filename in adrs().items():                                    # the index status is the ADR status
        st = STATUS.search(open(os.path.join(FOLDER, filename), encoding='utf-8').read())
        row = next((l for l in index.splitlines() if filename in l), '')
        assert st and st.group(1) in row, f'{filename}: the index says a different status'


def test_each_adr_has_the_right_form():
    errors = []
    for num, filename in adrs().items():
        text = open(os.path.join(FOLDER, filename), encoding='utf-8').read()
        if not text.startswith(f'# ADR-{num}: '): errors.append(f'{filename}: the title must start with "# ADR-{num}: "')
        data = DATA.search(text)
        if not data: errors.append(f'{filename}: missing "Data: YYYY-MM-DD"')
        else:
            try: datetime.date.fromisoformat(data.group(0).split(':', 1)[1].strip())
            except ValueError: errors.append(f'{filename}: invalid date')
        st = STATUS.search(text)
        if not st: errors.append(f'{filename}: invalid status')
        elif st.group(2) and st.group(2) not in adrs(): errors.append(f'{filename}: superseded by an ADR that does not exist')
    assert not errors, '\n'.join(errors)


def test_every_adr_reference_exists():
    existing = set(adrs())
    paths = subprocess.run(['git', '-C', ROOT, 'ls-files', '-co', '--exclude-standard'], capture_output=True, text=True, encoding='utf-8').stdout.split('\n')
    broken = []
    for a in filter(None, paths):
        if not a.endswith(('.py', '.md', '.toml', '.json', '.yml')): continue
        text = open(os.path.join(ROOT, a), encoding='utf-8', errors='replace').read()
        broken += [f'{a}: ADR-{n}' for n in REFERENCE.findall(text) if n not in existing and n != '0000']
    assert not broken, '\n'.join(broken)
