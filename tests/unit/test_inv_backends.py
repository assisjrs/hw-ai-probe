"""Plugins de backend: cada um com saídas/módulos FALSOS; o que não existe some sem erro."""
import types

from hw_ai_probe.inventory import backends, common
from hw_ai_probe.inventory.backends import cuda, directml, metal, openvino, rocm, vulkan

SMI = '0, Fake Discrete 8G, 8188, 555.10, 8.9\n'


def ctx(sistema='Linux', roda=None, modulos=None, achar=None):
    return common.Ctx(sistema=sistema, roda=roda or (lambda c, timeout=60: None), importar=lambda n: (modulos or {}).get(n), achar=achar or (lambda n: None))


def test_cuda_le_a_ferramenta_de_consulta():
    cmds = []
    def roda(cmd, timeout=60): cmds.append(cmd); return SMI
    r = cuda.detectar(ctx(roda=roda, achar=lambda n: '/x/' + n))
    assert cmds[0][1].startswith('--query-gpu=') and len(r) == 1
    assert r[0]['name'] == 'Fake Discrete 8G' and r[0]['memory_mb'] == 8188 and r[0]['driver_version'] == '555.10' and r[0]['type'] == 'gpu'
    assert r[0]['backend'] == {'name': 'cuda', 'index': 0} and r[0]['instructions'] == ['sm_89']
    assert r[0]['precisions'] == ['fp32', 'fp16', 'bf16', 'int8', 'fp8']


def test_cuda_tenta_de_novo_sem_o_campo_de_capacidade():
    def roda(cmd, timeout=60): return None if 'compute_cap' in cmd[1] else '0, Old GPU, 4096, 470.1\n'
    r = cuda.detectar(ctx(roda=roda, achar=lambda n: '/x/' + n))
    assert r[0]['name'] == 'Old GPU' and r[0]['instructions'] == [] and r[0]['precisions'] == ['fp32']


def test_cuda_some_sem_a_ferramenta_ou_com_saida_ruim():
    assert cuda.detectar(ctx()) is None
    assert cuda.detectar(ctx(roda=lambda c, timeout=60: 'lixo', achar=lambda n: '/x')) is None


class FakeCore:
    PROPS = {'CPU': {'FULL_DEVICE_NAME': 'Fake CPU X1', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'INT8', 'EXPORT_IMPORT']},
             'GPU.0': {'FULL_DEVICE_NAME': 'Fake iGPU (iGPU)', 'DEVICE_TYPE': 'Type.INTEGRATED', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'FP16', 'INT8']},
             'GPU.1': {'FULL_DEVICE_NAME': 'Fake Discrete 8G (dGPU)', 'DEVICE_TYPE': 'Type.DISCRETE', 'OPTIMIZATION_CAPABILITIES': ['FP32', 'FP16']},
             'NPU': {'FULL_DEVICE_NAME': 'Fake NPU 3'}}
    available_devices = list(PROPS)
    def get_property(self, d, p):
        if p in self.PROPS[d]: return self.PROPS[d][p]
        raise RuntimeError('no ' + p)


def test_openvino_com_modulo_falso():
    mod = types.SimpleNamespace(Core=FakeCore, __version__='2099.1')
    r = openvino.detectar(ctx(modulos={'openvino': mod}))
    por = {x['backend']['device']: x for x in r}
    assert set(por) == {'CPU', 'GPU.0', 'GPU.1', 'NPU'}
    assert por['CPU']['type'] == 'cpu' and por['GPU.0']['type'] == 'gpu' and por['GPU.0']['shared_memory'] is True and por['GPU.1']['shared_memory'] is False
    assert por['GPU.0']['name'] == 'Fake iGPU' and por['GPU.1']['precisions'] == ['fp32', 'fp16'] and por['NPU']['type'] == 'npu'
    assert por['CPU']['precisions'] == ['fp32', 'int8'] and por['NPU']['precisions'] == [] and por['GPU.1']['backend']['name'] == 'openvino'


def test_openvino_some_se_nao_importa_ou_quebra():
    assert openvino.detectar(ctx()) is None
    class Quebra:
        def __init__(self): raise RuntimeError('x')
    assert openvino.detectar(ctx(modulos={'openvino': types.SimpleNamespace(Core=Quebra)})) is None


def test_directml_so_com_o_provedor():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'])
    r = directml.detectar(ctx('Windows', modulos={'onnxruntime': ort}))
    assert r == [{'type': 'gpu', 'name': None, 'backend': {'name': 'directml'}, 'all': True}]
    assert directml.detectar(ctx('Windows', modulos={'onnxruntime': types.SimpleNamespace(get_available_providers=lambda: ['CPUExecutionProvider'])})) is None
    assert directml.detectar(ctx('Windows')) is None


VK = """Vulkan Instance Version: 1.3.280

Devices:
========
GPU0:
\tapiVersion         = 1.3.250
\tdriverVersion      = 555.10.0.0
\tvendorID           = 0x10de
\tdeviceID           = 0x28a0
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = Fake Discrete 8G
GPU1:
\tdriverVersion      = 1.2.3
\tvendorID           = 0x8086
\tdeviceID           = 0x7d55
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Fake iGPU
GPU2:
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe
"""


def test_vulkan_resumo_ignora_gpu_de_software():
    r = vulkan.detectar(ctx(roda=lambda c, timeout=60: VK, achar=lambda n: '/x/' + n))
    assert [(x['name'], x['backend'], x['shared_memory']) for x in r] == [('Fake Discrete 8G', {'name': 'vulkan', 'index': 0}, False),
                                                                          ('Fake iGPU', {'name': 'vulkan', 'index': 1}, True)]
    assert r[0]['driver_version'] == '555.10.0.0' and r[0]['model'] == 'pci:10de:28a0'
    assert vulkan.detectar(ctx()) is None


def test_rocm_json_falso():
    js = '{"card0": {"Card Series": "Fake Radeon 16G", "VRAM Total Memory (B)": "17163091968"}, "system": {"Driver version": "6.1"}}'
    r = rocm.detectar(ctx(roda=lambda c, timeout=60: js, achar=lambda n: '/x/' + n))
    assert len(r) == 1 and r[0]['name'] == 'Fake Radeon 16G' and r[0]['memory_mb'] == 16368 and r[0]['backend'] == {'name': 'rocm', 'index': 0}
    assert rocm.detectar(ctx()) is None and rocm.detectar(ctx(roda=lambda c, timeout=60: 'nao json', achar=lambda n: '/x')) is None


def test_metal_so_no_macos():
    js = '{"SPDisplaysDataType": [{"sppci_model": "Fake Silicon GPU", "spdisplays_vendor": "sppci_vendor_fake", "spdisplays_mtlgpufamilysupport": "spdisplays_metal3"}]}'
    r = metal.detectar(ctx('Darwin', roda=lambda c, timeout=60: js, achar=lambda n: '/x/' + n))
    assert r[0]['name'] == 'Fake Silicon GPU' and r[0]['backend'] == {'name': 'metal'}
    assert metal.detectar(ctx('Linux', roda=lambda c, timeout=60: js, achar=lambda n: '/x/' + n)) is None


def test_descoberta_dinamica_e_plugin_que_quebra_some_sem_erro(monkeypatch):
    nomes = [n for n, _ in backends.descobrir()]
    assert {'cuda', 'openvino', 'directml', 'vulkan', 'rocm', 'metal'} <= set(nomes)
    mod = types.SimpleNamespace(NOME='quebrado', detectar=lambda c: 1 / 0)
    monkeypatch.setattr(backends, 'descobrir', lambda: [('quebrado', mod)])
    assert backends.rodar_todos(ctx()) == []


# o módulo do backend pode morar noutro Python (o OpenVINO num ambiente só dele): HW_AI_PROBE_PYTHON_<BACKEND> diz qual
def test_openvino_noutro_python_pela_variavel(monkeypatch):
    import json
    cru = [{'device': d, 'name': p.get('FULL_DEVICE_NAME'), 'capabilities': p.get('OPTIMIZATION_CAPABILITIES') or [], 'device_type': p.get('DEVICE_TYPE')}
           for d, p in FakeCore.PROPS.items()]
    cmds = []
    def roda(cmd, timeout=60): cmds.append(cmd); return 'aviso qualquer\n' + json.dumps(cru) + '\n'
    monkeypatch.setenv('HW_AI_PROBE_PYTHON_OPENVINO', '/outro/python')
    r = openvino.detectar(ctx(roda=roda))
    assert cmds[0][:3] == ['/outro/python', '-I', '-c']
    por = {x['backend']['device']: x for x in r}
    assert set(por) == {'CPU', 'GPU.0', 'GPU.1', 'NPU'} and por['GPU.0']['name'] == 'Fake iGPU' and por['GPU.0']['shared_memory'] is True
    assert por['CPU']['precisions'] == ['fp32', 'int8'] and por['NPU']['type'] == 'npu'


def test_openvino_noutro_python_que_falha_some(monkeypatch):
    monkeypatch.setenv('HW_AI_PROBE_PYTHON_OPENVINO', '/outro/python')
    assert openvino.detectar(ctx(roda=lambda c, timeout=60: None)) is None
    assert openvino.detectar(ctx(roda=lambda c, timeout=60: 'não é json')) is None


# ---------------- o backend noutro Python, por arquivo de configuração da lib ou por busca, para qualquer plugin ----------------
import json, os


def test_python_do_backend_pela_variavel_pela_config_ou_pela_busca(tmp_path, monkeypatch):
    """a variável HW_AI_PROBE_PYTHON_<BACKEND> vence; depois o arquivo de configuração (backend_python); depois a busca nas pastas de
    python_search (cada ambiente é testado uma vez: o módulo importa ali?)"""
    for amb, rel in (('env_a', 'Scripts/python.exe'), ('env_b', 'bin/python')):
        p = tmp_path / 'ambientes' / amb / rel; p.parent.mkdir(parents=True); p.write_text('')
    py_b = str(tmp_path / 'ambientes' / 'env_b' / 'bin' / 'python')
    perguntas = []
    def roda(cmd, timeout=60):
        perguntas.append(cmd[0]); return json.dumps({'openvino': cmd[0] == py_b, 'onnxruntime': False})
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    c = common.Ctx(sistema='Linux', roda=roda, config={'python_search': [str(tmp_path / 'ambientes')]})
    assert c.python_de('openvino', 'openvino') == py_b and c.python_de('directml', 'onnxruntime') is None
    assert len(perguntas) == 3                      # o Python atual e cada ambiente uma vez só, para todos os backends
    c = common.Ctx(sistema='Linux', roda=roda, config={'backend_python': {'openvino': '/conf/python'}, 'python_search': [str(tmp_path / 'ambientes')]})
    assert c.python_de('openvino', 'openvino') == '/conf/python'
    monkeypatch.setenv('HW_AI_PROBE_PYTHON_OPENVINO', '/env/python')
    assert c.python_de('openvino', 'openvino') == '/env/python'


def test_openvino_noutro_python_pela_config_sem_variavel(monkeypatch):
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    cru = [{'device': 'NPU', 'name': 'Fake NPU 3', 'capabilities': ['FP16', 'INT8'], 'device_type': None}]
    cmds = []
    def roda(cmd, timeout=60): cmds.append(cmd); return json.dumps(cru)
    c = common.Ctx(sistema='Linux', roda=roda, importar=lambda n: None, achar=lambda n: None, config={'backend_python': {'openvino': '/conf/py'}})
    r = openvino.detectar(c)
    assert cmds[0][0] == '/conf/py' and r[0]['type'] == 'npu' and r[0]['backend'] == {'name': 'openvino', 'device': 'NPU'}


def test_a_config_vem_do_arquivo_da_lib(tmp_path, monkeypatch):
    arq = tmp_path / 'config.json'; arq.write_text(json.dumps({'backend_python': {'openvino': '/do/arquivo'}}), encoding='utf-8')
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(arq)); monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    assert common.Ctx(sistema='Linux').python_de('openvino', 'openvino') == '/do/arquivo'
    monkeypatch.setenv('HW_AI_PROBE_CONFIG', str(tmp_path / 'nao_existe.json'))
    assert common.Ctx(sistema='Linux', roda=lambda c, timeout=60: None).python_de('openvino', 'openvino') is None


def test_cada_plugin_sabe_dizer_o_que_instalar():
    from hw_ai_probe.inventory.common import dispositivo
    npu_intel = dispositivo('npu', name='AI Boost', vendor='Intel Corporation')
    gpu_nv = dispositivo('gpu', name='GeForce', vendor='NVIDIA')
    assert 'OpenVINO' in openvino.dica(npu_intel) and openvino.dica(gpu_nv) is None
    assert 'nvidia-smi' in cuda.dica(gpu_nv) and cuda.dica(npu_intel) is None


# ---------------- o DirectML por GPU (o índice dele é a ordem do DXGI), não mais 'todas' ----------------
ADAPTADORES = [{'index': 0, 'name': 'Fake iGPU', 'software': False}, {'index': 1, 'name': 'Fake Discrete 8G', 'software': False},
               {'index': 2, 'name': 'Basic Render', 'software': True}]


def test_directml_liga_cada_indice_a_sua_gpu():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'])
    c = ctx(sistema='Windows', modulos={'onnxruntime': ort}); c.dxgi = lambda: ADAPTADORES
    r = directml.detectar(c)
    assert r == [{'type': 'gpu', 'name': 'Fake iGPU', 'backend': {'name': 'directml', 'index': 0}},
                 {'type': 'gpu', 'name': 'Fake Discrete 8G', 'backend': {'name': 'directml', 'index': 1}}]   # o adaptador de software fica fora


def test_directml_noutro_python(monkeypatch):
    def roda(cmd, timeout=60): return 'aviso\n' + json.dumps(['DmlExecutionProvider', 'CPUExecutionProvider'])
    c = common.Ctx(sistema='Windows', roda=roda, importar=lambda n: None, achar=lambda n: None, config={'backend_python': {'directml': '/conf/py'}})
    c.dxgi = lambda: ADAPTADORES[:1]
    assert directml.detectar(c) == [{'type': 'gpu', 'name': 'Fake iGPU', 'backend': {'name': 'directml', 'index': 0}}]


def test_directml_sem_dxgi_vale_para_todas_como_antes():
    ort = types.SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider'])
    c = ctx(sistema='Windows', modulos={'onnxruntime': ort}); c.dxgi = lambda: []
    assert directml.detectar(c) == [{'type': 'gpu', 'name': None, 'backend': {'name': 'directml'}, 'all': True}]



def _roda_por_modulo(tem):
    """uma sonda falsa que responde só pelos módulos pedidos, como a de verdade: {módulo: importa?}"""
    def roda(cmd, timeout=60): return json.dumps({m: tem(cmd[0], m) for m in cmd[4:]})
    return roda


def test_a_busca_sonda_de_novo_um_modulo_que_o_cache_nao_tem(tmp_path, monkeypatch):
    """o cache guardava só os módulos da primeira sonda (OpenVINO, DirectML): pedir o torch depois achava o ambiente no cache sem
    a chave e desistia, então a CUDA não era medida quando o OpenVINO tinha sido procurado antes"""
    p = tmp_path / 'ambientes' / 'env' / 'bin' / 'python'; p.parent.mkdir(parents=True); p.write_text('')
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_CUDA', raising=False); monkeypatch.delenv('HW_AI_PROBE_PYTHON_OPENVINO', raising=False)
    c = common.Ctx(sistema='Linux', roda=_roda_por_modulo(lambda py, m: py == str(p) and m == 'torch'),
                  config={'python_search': [str(tmp_path / 'ambientes')]})
    assert c.python_de('openvino', 'openvino') is None
    assert c.python_de('cuda', 'torch') == str(p)


def test_a_busca_comeca_pelo_proprio_python(monkeypatch):
    """quem instala a lib no mesmo ambiente do PyTorch (ou do OpenVINO) não precisa configurar nada"""
    import sys
    monkeypatch.delenv('HW_AI_PROBE_PYTHON_CUDA', raising=False)
    c = common.Ctx(sistema='Linux', roda=_roda_por_modulo(lambda py, m: py == sys.executable and m == 'torch'), config={})
    assert c.python_de('cuda', 'torch') == sys.executable


def test_toda_sonda_em_outro_python_roda_isolada():
    """'python -c' põe a pasta atual no caminho de import — um openvino.py ou torch.py ali seria
    executado no lugar do pacote. Toda chamada a outro Python vai com -I (isolado)."""
    import json
    from hw_ai_probe.inventory import common
    vistos = []
    def roda(cmd, timeout=60): vistos.append(cmd); return json.dumps({'openvino': True, 'ok': True})
    c = common.Ctx(sistema='Windows', roda=roda, config={'backend_python': {}, 'python_search': []})
    c.config = {'python_search': []}
    import os
    os.environ['HW_AI_PROBE_PYTHON_TESTE'] = 'C:/py/python.exe'
    try:
        c.noutro_python('teste', 'openvino', 'print(1)')
        c._aceita('C:/py/python.exe', 'teste', ('print(1)', lambda d: True))
    finally: del os.environ['HW_AI_PROBE_PYTHON_TESTE']
    pythons = [x for x in vistos if x and x[0].endswith('python.exe')]
    assert pythons and all(x[1] == '-I' for x in pythons), pythons
