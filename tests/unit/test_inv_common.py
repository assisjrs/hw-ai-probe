"""Peças comuns do inventário: casar nomes, integrar o que um plugin achou, numerar ids, tirar dados pessoais (dados falsos)."""
from hw_ai_probe.inventory import common
from hw_ai_probe.inventory.common import dispositivo


def test_dispositivo_tem_todas_as_chaves_do_esquema():
    d = dispositivo('gpu', name='X')
    assert set(d) == {'id', 'type', 'identified', 'vendor', 'name', 'model', 'driver_version', 'firmware_version', 'memory_mb',
                      'shared_memory', 'max_pcie_generation', 'max_pcie_lane_count', 'instructions', 'precisions', 'backends', 'hint', 'raw'}
    assert d['identified'] is True and d['shared_memory'] is False and d['backends'] == [] and d['id'] is None and d['hint'] is None


def test_nomes_casam_ignorando_marca_registrada_e_sufixo():
    assert common.nomes_casam('Fake(R) Core(TM) Chip 9', 'Fake Core Chip 9')
    assert common.nomes_casam('Fake(R) Arco(TM) Graphics (iGPU)', 'Fake(R) Arco(TM) Graphics')
    assert not common.nomes_casam('Fake Chip 9', 'Other Chip 7')


def test_integrar_casa_por_nome_e_acrescenta_backend():
    devs = [dispositivo('gpu', name='Fake Discrete 8G', memory_mb=None), dispositivo('gpu', name='Fake Graphics')]
    achados = [{'type': 'gpu', 'name': 'Fake Discrete 8G', 'vendor': 'FakeCorp', 'memory_mb': 8188, 'precisions': ['fp16'],
                'backend': {'name': 'cuda', 'index': 0}}]
    common.integrar(devs, achados)
    assert len(devs) == 2 and devs[0]['memory_mb'] == 8188 and devs[0]['vendor'] == 'FakeCorp'
    assert devs[0]['backends'] == [{'name': 'cuda', 'index': 0}] and devs[0]['precisions'] == ['fp16'] and devs[1]['backends'] == []


def test_integrar_nao_sobrescreve_o_que_o_sistema_ja_deu_mas_une_listas():
    devs = [dispositivo('gpu', name='G', memory_mb=1000, precisions=['fp32'])]
    common.integrar(devs, [{'type': 'gpu', 'name': 'G', 'memory_mb': 2000, 'precisions': ['fp16', 'fp32'], 'backend': {'name': 'a'}}])
    assert devs[0]['memory_mb'] == 1000 and devs[0]['precisions'] == ['fp32', 'fp16']


def test_integrar_dois_iguais_consome_um_de_cada_vez():
    devs = [dispositivo('gpu', name='Twin'), dispositivo('gpu', name='Twin')]
    common.integrar(devs, [{'type': 'gpu', 'name': 'Twin', 'backend': {'name': 'x', 'index': 0}},
                          {'type': 'gpu', 'name': 'Twin', 'backend': {'name': 'x', 'index': 1}}])
    assert [d['backends'] for d in devs] == [[{'name': 'x', 'index': 0}], [{'name': 'x', 'index': 1}]]


def test_integrar_o_que_o_sistema_nao_listou_vira_dispositivo_novo():
    devs = [dispositivo('cpu', name='C')]
    common.integrar(devs, [{'type': 'gpu', 'name': 'Ghost GPU', 'vendor': 'V', 'backend': {'name': 'vulkan', 'index': 0}}])
    assert len(devs) == 2 and devs[1]['type'] == 'gpu' and devs[1]['identified'] is True and devs[1]['backends'][0]['name'] == 'vulkan'


def test_ids_por_tipo_mais_memoria_dedicada_primeiro_empate_pela_ordem():
    devs = [dispositivo('gpu', name='integrated', shared_memory=True, memory_mb=64000), dispositivo('gpu', name='small', memory_mb=4000),
            dispositivo('gpu', name='big', memory_mb=8000), dispositivo('gpu', name='small2', memory_mb=4000), dispositivo('cpu', name='c')]
    common.atribuir_ids(devs)
    assert {d['name']: d['id'] for d in devs} == {'big': 'gpu.0', 'small': 'gpu.1', 'small2': 'gpu.2', 'integrated': 'gpu.3', 'c': 'cpu.0'}
    assert [d['name'] for d in devs][:2] == ['c', 'big']                                   # a lista sai ordenada por tipo e id


def test_tipo_por_texto():
    assert common.tipo_por_texto('Fake Neural Processing Unit') == 'npu'
    assert common.tipo_por_texto('Fake NPU 3') == 'npu'
    assert common.tipo_por_texto('Mystery thing') is None


def test_sanitizar_tira_pasta_do_usuario_usuario_e_computador():
    d = {'p': 'C:\\Users\\fulano\\x\\y', 'q': ['/home/fulano/a', 'maquina-do-fulano'], 'n': 3, 'h': 'PC-FAKE-01 ok'}
    out = common.sanitizar(d, home='C:\\Users\\fulano', usuario='fulano', host='PC-FAKE-01')
    assert out['p'] == '~\\x\\y' and out['n'] == 3
    assert out['q'][0] == '/home/<user>/a' or out['q'][0] == '~/a' or 'fulano' not in out['q'][0]
    assert 'fulano' not in str(out) and 'PC-FAKE-01' not in str(out)
    assert common.sanitizar('C:/Users/fulano/z', home='C:\\Users\\fulano', usuario='fulano', host='h') == '~/z'


# 'known' misturava "o sistema sabe o que é" com "dá para rodar IA nele".
# Agora: identified (o sistema disse o que é) e backends (como rodar IA; pode ser vazia), com a dica do que instalar quando não há backend.
def test_a_dica_do_que_instalar_vem_dos_plugins_so_para_acelerador_sem_backend():
    import types
    sem = dispositivo('npu', name='Fake NPU', vendor='FakeVendor'); com = dispositivo('gpu', name='G', backends=[{'name': 'x'}])
    cpu = dispositivo('cpu', name='C', vendor='FakeVendor'); outra = dispositivo('gpu', name='Outra', vendor='OtherVendor')
    p1 = types.SimpleNamespace(dica=lambda d: 'install FakeRuntime' if d['vendor'] == 'FakeVendor' else None)
    p2 = types.SimpleNamespace(dica=lambda d: None)
    common.dar_dicas([sem, com, cpu, outra], [('p2', p2), ('p1', p1), ('sem_dica', types.SimpleNamespace())])
    assert sem['hint'] == 'install FakeRuntime' and com['hint'] is None and cpu['hint'] is None and outra['hint'] is None


def test_placas_iguais_desempatam_pela_ordem_pci():
    """duas placas com a mesma memória ficavam na ordem em que o sistema as listou (estável, não garantida); agora a ordem PCI
    desempata — a memória continua mandando (gpu.0 é a mais forte; quem usa a lib conta com isso)"""
    def g(slot, mem=8192): return common.dispositivo('gpu', name='Twin', memory_mb=mem, raw={'pci_slot': slot})
    devs = [g('0000:03:00.0'), g('0000:01:00.0'), g('0000:02:00.0', 4096), common.dispositivo('gpu', name='sem slot', memory_mb=8192)]
    common.atribuir_ids(devs)
    assert [(d['id'], d['raw'].get('pci_slot')) for d in devs] == [('gpu.0', '0000:01:00.0'), ('gpu.1', '0000:03:00.0'), ('gpu.2', None),
                                                                     ('gpu.3', '0000:02:00.0')]
