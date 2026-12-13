"""A capacidade de IA de cada chip, declarada (o catálogo do
runtime ou a conta pelo hardware) e medida (multiplicação de matrizes em int8 e fp16 e matriz × vetor para a banda, conferidas
contra a CPU), e o score contra uma referência fixa. Dados FALSOS aqui; a medição de verdade roda fora da suíte (aquece os chips)."""
import json
import types

import pytest

from hw_ai_probe import contract, ai
from hw_ai_probe.inventory import common


def _inv():
    cpu = common.dispositivo('cpu', id='cpu.0', name='Fake CPU', instructions=['sse', 'avx2', 'fma', 'avx_vnni'],
                            raw={'core_count': 16, 'thread_count': 22, 'base_clock_mhz': 3000})
    cpu['backends'] = [{'name': 'openvino', 'device': 'CPU'}]
    rtx = common.dispositivo('gpu', id='gpu.0', name='Fake Discrete 8G', memory_mb=8188)
    rtx['backends'] = [{'name': 'cuda', 'index': 0}, {'name': 'openvino', 'device': 'GPU.1'}]
    igpu = common.dispositivo('gpu', id='gpu.1', name='Fake iGPU', memory_mb=128, shared_memory=True)
    igpu['backends'] = [{'name': 'openvino', 'device': 'GPU.0'}]
    npu = common.dispositivo('npu', id='npu.0', name='Fake NPU')
    npu['backends'] = [{'name': 'openvino', 'device': 'NPU'}]
    return {'devices': [cpu, rtx, igpu, npu], 'memory': {'memory_mb': 32000, 'modules': [
        {'memory_mb': 16000, 'speed_mhz': 7467, 'type': 'LPDDR5'}, {'memory_mb': 16000, 'speed_mhz': 7467, 'type': 'LPDDR5'}]}}


# ---------------- declarada ----------------
def test_a_cpu_pela_conta_das_instrucoes_nucleos_e_clock():
    c = ai.cpu_declarada(_inv()['devices'][0])
    assert c['declared_int8_tops'] == pytest.approx(16 * 3e9 * 128 / 1e12, abs=0.01)        # VNNI de 256 bits: 128 op/ciclo/núcleo
    assert c['declared_fp16_tops'] == pytest.approx(16 * 3e9 * 32 / 1e12, abs=0.01)         # AVX2 + FMA: 32 op/ciclo (fp16 vira fp32)
    sem = common.dispositivo('cpu', id='cpu.0', instructions=['sse'], raw={'thread_count': 4})
    assert ai.cpu_declarada(sem) == {'declared_int8_tops': None, 'declared_fp16_tops': None}   # sem núcleos e clock: não se sabe


def test_a_banda_declarada_da_ram_pelos_modulos():
    assert ai.banda_da_ram(_inv()['memory']) == pytest.approx(2 * 7467e6 * 8 / 1e9, rel=1e-3)   # cada módulo, um canal de 64 bits
    assert ai.banda_da_ram({'memory_mb': 1, 'modules': []}) is None


def test_a_nvidia_pela_conta_do_driver():
    from hw_ai_probe.inventory.backends import cuda
    attrs = {0: {16: 24, 13: 2010000, 36: 8001000, 37: 128, 75: 8, 76: 9}}
    r = cuda.capacidade(None, atributos=lambda: attrs)
    assert r == [{'backend': 'cuda', 'index': 0, 'declared_int8_tops': pytest.approx(98.8, abs=0.1),
                  'declared_fp16_tops': pytest.approx(49.4, abs=0.1), 'declared_memory_bandwidth_gb_s': pytest.approx(256.0, abs=0.1),
                  'declared_source': 'driver: SM count × clock × the per-SM dense rate of compute capability 8.9'}]


def test_a_nvidia_de_arquitetura_desconhecida_fica_sem_tops_mas_com_banda():
    from hw_ai_probe.inventory.backends import cuda
    r = cuda.capacidade(None, atributos=lambda: {0: {16: 100, 13: 2000000, 36: 10000000, 37: 256, 75: 15, 76: 0}})[0]
    assert r['declared_int8_tops'] is None and r['declared_memory_bandwidth_gb_s'] == pytest.approx(640.0)


def test_o_openvino_pelo_catalogo_dele_sem_os_zeros():
    from hw_ai_probe.inventory.backends import openvino
    cru = [{'device': 'GPU.0', 'gops': {'f16': 9216.0, 'f32': 4608.0, 'i8': 18432.0, 'u8': 18432.0}},
           {'device': 'GPU.1', 'gops': {'f16': 0.0, 'i8': 0.0}}, {'device': 'CPU', 'gops': None}]
    r = openvino.capacidade_de(cru)
    assert r == [{'backend': 'openvino', 'device': 'GPU.0', 'declared_int8_tops': 18.4, 'declared_fp16_tops': 9.2,
                  'declared_memory_bandwidth_gb_s': None, 'declared_source': 'OpenVINO DEVICE_GOPS'}]


def test_a_declarada_junta_as_fontes_por_dispositivo():
    def plugins():
        return [{'backend': 'cuda', 'index': 0, 'declared_int8_tops': 98.8, 'declared_fp16_tops': 49.4, 'declared_memory_bandwidth_gb_s': 256.0,
                 'declared_source': 'driver'},
                {'backend': 'openvino', 'device': 'GPU.0', 'declared_int8_tops': 18.4, 'declared_fp16_tops': 9.2,
                 'declared_memory_bandwidth_gb_s': None, 'declared_source': 'OpenVINO DEVICE_GOPS'}]
    r = {x['device']: x for x in ai.declarada(_inv(), plugins=plugins)}
    assert r['gpu.0']['declared_int8_tops'] == 98.8 and r['gpu.0']['memory_mb'] == 8188
    assert r['gpu.1']['declared_memory_bandwidth_gb_s'] == pytest.approx(119.5, abs=0.1)        # integrada: a banda da RAM
    assert r['gpu.1']['memory_mb'] == 16000                                                      # integrada: metade da RAM
    assert r['npu.0']['declared_int8_tops'] is None and r['npu.0']['memory_mb'] == 16000
    assert r['cpu.0']['memory_mb'] == 32000 and r['cpu.0']['declared_int8_tops'] == pytest.approx(6.14, abs=0.01)
    assert all(contract.validar(x, 'capability_row') == [] for x in r.values())


# ---------------- score ----------------
def test_a_referencia_vale_1000_e_o_score_cresce_sem_teto():
    ref = ai.REFERENCIA
    base = {'int8_tops': ref['compute_tops'], 'fp16_tops': ref['compute_tops'], 'memory_bandwidth_gb_s': ref['memory_bandwidth_gb_s'],
            'memory_mb': ref['memory_mb']}
    assert ai.score_chip(base) == 1000
    dobro = {k: v * 2 for k, v in base.items()}
    assert ai.score_chip(dobro) == 2000                                                         # máquina futura: passa de 1000
    metade = {k: v / 8 for k, v in base.items()}
    assert ai.score_chip(metade) == 125                                                         # máquina antiga: abaixo de 1000


def test_o_score_usa_a_precisao_que_conferiu_e_some_sem_medida():
    ref = ai.REFERENCIA
    so_fp16 = {'int8_tops': None, 'fp16_tops': ref['compute_tops'], 'memory_bandwidth_gb_s': ref['memory_bandwidth_gb_s'], 'memory_mb': ref['memory_mb']}
    assert ai.score_chip(so_fp16) == 1000
    assert ai.score_chip({**so_fp16, 'fp16_tops': None}) is None
    assert ai.score_chip({**so_fp16, 'memory_bandwidth_gb_s': None}) is None


def test_o_score_da_maquina_e_o_melhor_chip_e_a_soma():
    m = ai.score_maquina([{'device': 'cpu.0', 'score': 300}, {'device': 'gpu.0', 'score': 2500}, {'device': 'npu.0', 'score': None}])
    assert {k: m[k] for k in ('best_score', 'best_device', 'total_score')} == {'best_score': 2500, 'best_device': 'gpu.0', 'total_score': 2800}


# ---------------- medida (plugins falsos) ----------------
def _medidor(valores):
    return lambda ctx, alvo, segundos: valores.get(('openvino', alvo))


def test_a_medida_que_nao_conferiu_nao_entra():
    inv = _inv()
    medidas = {('openvino', 'GPU.0'): {'int8_tops': 1.8, 'fp16_tops': 3.2, 'memory_bandwidth_gb_s': 88.0, 'transfer_gb_s': None,
                                       'compile_s': 3.0, 'startup_s': 4.0, 'release_s': 0.2, 'memory_released': None, 'precision': 'f16', 'checked': {'int8': False, 'fp16': True, 'bandwidth': True},
                                       'check': 'int8: result off by 100% (inf)'}}
    r = ai.medir(inv, None, ['gpu.1'], medidores={'openvino': _medidor(medidas)}, declarada_de=lambda inv: [])
    g = r['devices'][0]
    assert g['int8_tops'] is None and g['fp16_tops'] == 3.2 and g['checked'] is False and 'int8' in g['check']
    assert g['score'] == ai.score_chip(g) and g['score'] is not None


def test_sem_runtime_que_mede_a_linha_diz_o_que_fazer():
    inv = _inv(); inv['devices'][3]['backends'] = []
    r = ai.medir(inv, None, ['npu.0'], medidores={}, declarada_de=lambda inv: [])
    n = r['devices'][0]
    assert n['score'] is None and n['checked'] is False and n['problem'] and n['hint']


def test_a_placa_com_dois_runtimes_e_medida_pelos_dois_e_fica_com_o_que_mede():
    inv = _inv()
    vistos = []
    def cuda(ctx, alvo, s): vistos.append(('cuda', alvo)); return {'int8_tops': 21.0, 'fp16_tops': 24.0, 'memory_bandwidth_gb_s': 247.0,
                                                                  'transfer_gb_s': 12.0, 'compile_s': 0.5, 'startup_s': 3.0,
                                                                  'release_s': 0.1, 'memory_released': True, 'precision': 'f16',
                                                                  'checked': {'int8': True, 'fp16': True, 'bandwidth': True}, 'check': 'ok'}
    def ov(ctx, alvo, s): vistos.append(('openvino', alvo)); return None
    r = ai.medir(inv, None, ['gpu.0'], medidores={'cuda': cuda, 'openvino': ov}, declarada_de=lambda inv: [])
    assert vistos == [('cuda', 0), ('openvino', 'GPU.1')] and r['devices'][0]['backend'] == 'cuda' and r['devices'][0]['checked'] is True


def test_a_saida_do_benchmark_de_ia_segue_o_contrato():
    inv = _inv()
    ok = {'int8_tops': 2.0, 'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 60.0, 'transfer_gb_s': None, 'compile_s': 0.2, 'startup_s': 1.0,
          'release_s': 0.1, 'memory_released': None, 'precision': 'f32',
          'checked': {'int8': True, 'fp16': True, 'bandwidth': True}, 'check': 'ok'}
    r = ai.medir(inv, None, None, medidores={'openvino': lambda c, a, s: ok if a == 'CPU' else None}, declarada_de=lambda inv: [])
    assert contract.validar(r, 'run benchmark ai') == []
    assert r['reference'] == ai.REFERENCIA and {'best_score', 'best_device', 'total_score', 'total_int8_tops'} <= set(r['machine'])
    json.dumps(r)


# ---------------- os comandos ----------------
def test_get_capability_e_run_benchmark_ai_no_console(monkeypatch, capsys, tmp_path):
    from hw_ai_probe import __main__ as main
    inv = _inv()
    monkeypatch.setattr(ai, 'capacidades_dos_plugins', lambda ctx=None: [])
    ok = {'int8_tops': 2.0, 'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 60.0, 'transfer_gb_s': None, 'compile_s': 0.2, 'startup_s': 1.0,
          'release_s': 0.1, 'memory_released': None, 'precision': 'f32', 'checked': {'int8': True, 'fp16': True, 'bandwidth': True}, 'check': 'ok'}
    monkeypatch.setattr(ai, 'medidores_dos_plugins', lambda: {'openvino': lambda c, a, s: ok if a == 'CPU' else None})
    con = main.console(levantar=lambda: inv)
    assert con.rodar(['get', 'capability', '-o', 'json']) == 0
    linhas = json.loads(capsys.readouterr().out); assert contract.validar(linhas, 'get capability') == []
    alvo = tmp_path / 'ai.json'
    assert con.rodar(['run', 'benchmark', 'ai', 'cpu.0', '--seconds', '1', '--file', str(alvo)]) == 0
    tela = capsys.readouterr().out
    assert 'SCORE' in tela and 'best_score' in tela and 'cpu.0' in tela                          # a tabela dos chips dentro do resumo
    gravado = json.loads(alvo.read_text(encoding='utf-8'))
    assert contract.validar(gravado, 'run benchmark ai') == [] and [d['device'] for d in gravado['devices']] == ['cpu.0']
    assert con.rodar(['run', 'benchmark', 'ai', 'gpu.9']) == 2                                     # dispositivo que não existe
    assert con.rodar(['run', 'benchmark', 'ai', '--seconds', 'x']) == 2
    capsys.readouterr()
    assert con.rodar(['explain', 'capability', '-o', 'json']) == 0 and 'declared_int8_tops' in capsys.readouterr().out


def test_os_scripts_de_medida_rodam_isolados_da_pasta_dos_plugins():
    """o script mora ao lado do plugin openvino.py: sem -I, 'import openvino' pegava o plugin, e a medida de verdade falhava calada"""
    from hw_ai_probe.inventory.backends import cuda, openvino
    vistos = []
    ctx = type('C', (), {'python_de': lambda self, *a, **k: 'py', 'importar': lambda self, n: None,
                         'roda': lambda self, cmd, t: vistos.append(cmd) or '{"problem": "x"}'})()
    openvino.medir_ia(ctx, 'CPU', 1); cuda.medir_ia(ctx, 0, 1)
    assert all(c[1] == '-I' for c in vistos) and len(vistos) == 2


def test_o_leiame_diz_a_mesma_referencia_do_codigo():
    """a referência mora no código (REFERENCIA); o README descreve: um número trocado num lado só quebra aqui"""
    import os
    texto = open(os.path.join(os.path.dirname(__file__), '..', '..', 'README.md'), encoding='utf-8').read()
    r = ai.REFERENCIA
    assert f"{r['compute_tops']:g} TOPS, {r['memory_bandwidth_gb_s']:g} GB/s, {r['memory_mb'] // 1024} GB" in texto
    assert f"{r['score']} × ∛(computação/{r['compute_tops']:g} TOPS × banda/{r['memory_bandwidth_gb_s']:g} GB/s × memória/{r['memory_mb'] // 1024} GB)" in texto


# ---------------- validações da pontuação e dos formatos de saída ----------------
def test_teste_que_nao_rodou_nao_deixa_a_linha_conferida():
    """o int8 não compilou: o script grava checked['int8']=False e nenhum número; a linha não pode sair checked=True"""
    so_fp16 = {'fp16_tops': 1.0, 'memory_bandwidth_gb_s': 60.0, 'checked': {'int8': False, 'fp16': True, 'bandwidth': True}, 'check': 'int8: x'}
    r = ai.medir(_inv(), None, ['cpu.0'], medidores={'openvino': lambda c, a, s: so_fp16}, declarada_de=lambda inv: [])
    assert r['devices'][0]['checked'] is False and r['checked'] is False
    vazio = {'checked': {}, 'check': ''}
    r = ai.medir(_inv(), None, ['cpu.0'], medidores={'openvino': lambda c, a, s: vazio}, declarada_de=lambda inv: [])
    assert r['devices'][0]['checked'] is False and r['checked'] is False


def test_a_nvidia_numera_as_placas_pela_ordem_pci_como_o_nvidia_smi():
    """o driver numera a mais rápida primeiro; o inventário (nvidia-smi) numera pela ordem PCI: sem casar, a medida ia para a outra placa"""
    from hw_ai_probe.inventory.backends import cuda
    lenta = {16: 10, 13: 1000000, 36: 1000000, 37: 64, 75: 8, 76: 6, 50: 0, 33: 1, 34: 0}       # barramento 1
    rapida = {16: 100, 13: 2000000, 36: 10000000, 37: 256, 75: 8, 76: 9, 50: 0, 33: 2, 34: 0}   # barramento 2, mas ordinal 0 no driver
    r = {x['index']: x for x in cuda.capacidade(None, atributos=lambda: {0: rapida, 1: lenta})}
    assert r[0]['declared_fp16_tops'] < r[1]['declared_fp16_tops']


def test_no_linux_a_cpu_tem_o_clock_base_para_a_conta(tmp_path):
    from test_inv_linux import monta, escreve
    ctx = monta(tmp_path); escreve(str(tmp_path), 'sys/devices/system/cpu/cpu0/cpufreq/base_frequency', '2400000\n')
    from hw_ai_probe.inventory import linux
    cpu = linux.coletar(ctx)['devices'][0]
    assert cpu['raw']['base_clock_mhz'] == 2400
    ctx2 = monta(tmp_path / 'b'); escreve(str(tmp_path / 'b'), 'sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq', '3000000\n')
    assert linux.coletar(ctx2)['devices'][0]['raw']['base_clock_mhz'] is None        # o máximo (turbo) não é o base: fica sem


# ---------------- os TOPS de cada teste e todos os runtimes do chip ----------------
def _m(int8, fp16, bw, testes):
    return {'int8_tops': int8, 'fp16_tops': fp16, 'memory_bandwidth_gb_s': bw, 'transfer_gb_s': None, 'compile_s': 0.1, 'startup_s': 1.0,
            'release_s': 0.1, 'memory_released': None, 'precision': 'f16', 'checked': {'int8': True, 'fp16': True, 'bandwidth': True},
            'check': 'ok', 'tests': testes}


def test_cada_teste_aparece_e_o_chip_fica_com_o_melhor_runtime():
    """o chip é medido por todos os runtimes que sabem medir; ele fica com o de maior score, e cada teste de cada runtime
    aparece"""
    t_cuda = [{'test': 'matmul 4096', 'precision': 'fp16', 'throughput_tops': 24.0, 'error_pct': 0.04, 'checked': True}]
    t_ov = [{'test': 'matmul 4096', 'precision': 'fp16', 'throughput_tops': 9.0, 'error_pct': 0.2, 'checked': True},
            {'test': 'conv3x3 512ch 28x28', 'precision': 'int8', 'throughput_tops': None, 'error_pct': None, 'checked': False}]
    medidores = {'cuda': lambda c, a, s: _m(21.0, 24.0, 246.0, t_cuda), 'openvino': lambda c, a, s: _m(8.0, 9.0, 200.0, t_ov) if a == 'GPU.1' else None}
    r = ai.medir(_inv(), None, ['gpu.0'], medidores=medidores, declarada_de=lambda inv: [])
    g = r['devices'][0]
    assert g['backend'] == 'cuda' and g['fp16_tops'] == 24.0
    assert [(t['device'], t['backend'], t['test'], t['precision']) for t in r['tests']] == [
        ('gpu.0', 'cuda', 'matmul 4096', 'fp16'), ('gpu.0', 'openvino', 'matmul 4096', 'fp16'), ('gpu.0', 'openvino', 'conv3x3 512ch 28x28', 'int8')]
    assert contract.validar(r, 'run benchmark ai') == []


def test_a_tabela_dos_testes_aparece_no_relatorio(monkeypatch, capsys):
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'capacidades_dos_plugins', lambda ctx=None: [])
    t = [{'test': 'matmul 4096', 'precision': 'int8', 'throughput_tops': 2.1, 'error_pct': 1.8, 'checked': True}]
    monkeypatch.setattr(ai, 'medidores_dos_plugins', lambda: {'openvino': lambda c, a, s: _m(2.1, 0.6, 65.0, t) if a == 'CPU' else None})
    assert main.console(levantar=_inv).rodar(['run', 'benchmark', 'ai', 'cpu.0']) == 0
    tela = capsys.readouterr().out
    assert 'THROUGHPUT_TOPS' in tela and 'matmul 4096' in tela and 'SCORE' in tela


# ---------------- falhas de borda das medidas ----------------
def test_o_runtime_todo_conferido_ganha_do_parcial_de_score_maior():
    parcial = {**_m(None, 30.0, 300.0, []), 'checked': {'int8': False, 'fp16': True, 'bandwidth': True}}
    inteiro = _m(20.0, 20.0, 240.0, [])
    r = ai.medir(_inv(), None, ['gpu.0'], medidores={'cuda': lambda c, a, s: parcial,
                                                       'openvino': lambda c, a, s: inteiro if a == 'GPU.1' else None},
                 declarada_de=lambda inv: [])
    g = r['devices'][0]
    assert g['backend'] == 'openvino' and g['checked'] is True


def test_o_problema_do_outro_runtime_fica_no_relatorio():
    r = ai.medir(_inv(), None, ['gpu.0'], medidores={'cuda': lambda c, a, s: {'problem': 'the CUDA measurement failed: out of memory'},
                                                       'openvino': lambda c, a, s: _m(1.0, 1.0, 50.0, []) if a == 'GPU.1' else None},
                 declarada_de=lambda inv: [])
    assert r['devices'][0]['backend'] == 'openvino' and 'out of memory' in r['devices'][0]['check']


def test_a_precisao_usada_tem_a_mesma_grafia_dos_testes():
    r = ai.medir(_inv(), None, ['cpu.0'], medidores={'openvino': lambda c, a, s: {**_m(2.0, 0.6, 60.0, []), 'precision': 'f32'}},
                 declarada_de=lambda inv: [])
    assert r['devices'][0]['fp16_runs_as'] == 'fp32' and 'precision' not in r['devices'][0]


def test_o_teste_da_cuda_nao_da_erro_zero_na_falha_e_libera_sem_derrubar():
    """o int8 reprovado saía com error_pct 0,0; um erro não finito quebraria o contrato; a falta de memória derrubava o script.
    Roda sem placa: o _teste só usa as funções que recebe"""
    torch = pytest.importorskip('torch')
    import importlib.util, os
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_medir_cuda_teste', caminho); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    out, melhor, notas = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._teste('a', 'int8', out, melhor, notas, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (False, None, 'different'), 0.01)
    mod._teste('b', 'fp16', out, melhor, notas, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (False, float('nan'), 'nan'), 0.01)
    def sem_memoria(): raise RuntimeError('CUDA out of memory')
    mod._teste('c', 'fp16', out, melhor, notas, sem_memoria, lambda a, b: 0, 1, lambda c, a, b: (True, 0.0, 'ok'), 0.01)
    assert [(t['test'], t['error_pct'], t['checked']) for t in out['tests']] == [('a', None, False), ('b', None, False), ('c', None, False)]
    assert any('out of memory' in n for n in notas) and melhor == {'fp16': None, 'int8': None}


# ---------------- a latência de cada teste ----------------
def test_a_latencia_de_cada_teste_chega_ao_relatorio():
    """os TOPS são vazão (muitas requisições juntas); latency_ms é uma requisição sozinha — o que conta para voz em
    tempo real e o primeiro token de um LLM"""
    t = [{'test': 'matmul 4096', 'precision': 'fp16', 'throughput_tops': 3.1, 'latency_ms': 44.5, 'error_pct': 0.2, 'checked': True}]
    r = ai.medir(_inv(), None, ['gpu.1'], medidores={'openvino': lambda c, a, s: _m(6.0, 3.1, 44.0, t) if a == 'GPU.0' else None},
                 declarada_de=lambda inv: [])
    assert r['tests'][0]['latency_ms'] == 44.5 and contract.validar(r, 'run benchmark ai') == []


def test_o_teste_da_cuda_mede_a_latencia_so_do_que_conferiu():
    pytest.importorskip('torch')
    import importlib.util, os
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_medir_cuda_lat', caminho); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.torch.cuda.synchronize = lambda: None                                   # sem placa: a conta falsa é instantânea
    out, melhor, notas = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._teste('ok', 'fp16', out, melhor, notas, lambda: (1, 2), lambda a, b: 0, 10 ** 9, lambda c, a, b: (True, 0.001, 'ok'), 0.01)
    mod._teste('ruim', 'fp16', out, melhor, notas, lambda: (1, 2), lambda a, b: 0, 10 ** 9, lambda c, a, b: (False, 0.5, 'x'), 0.01)
    ok, ruim = out['tests']
    assert ok['latency_ms'] is not None and ok['latency_ms'] >= 0 and ruim['latency_ms'] is None


# ---------------- a precisão real de execução ----------------
def test_int8_emulado_nao_conta_e_o_nao_informado_conta_com_nota():
    """um runtime que ignore a quantização e rode o 'int8' em fp16 passaria na conferência; o script lê a precisão real de execução
    do modelo compilado (int8_runs_as): emulado não conta; não informado (a NPU não abre o modelo) conta"""
    emulado = {**_m(9.0, 3.0, 50.0, []), 'int8_runs_as': 'fp16'}
    r = ai.medir(_inv(), None, ['gpu.1'], medidores={'openvino': lambda c, a, s: emulado if a == 'GPU.0' else None}, declarada_de=lambda inv: [])
    g = r['devices'][0]
    assert g['int8_tops'] is None and g['checked'] is False and 'emulated' in g['check'] and g['int8_runs_as'] == 'fp16'
    calado = {**_m(4.7, 2.8, 47.0, []), 'int8_runs_as': None}
    n = ai.medir(_inv(), None, ['npu.0'], medidores={'openvino': lambda c, a, s: calado if a == 'NPU' else None}, declarada_de=lambda inv: [])['devices'][0]
    assert n['int8_tops'] == 4.7 and n['checked'] is True and n['int8_runs_as'] is None
    assert contract.validar(r, 'run benchmark ai') == []


def test_a_cuda_confere_linhas_do_comeco_ao_fim():
    """conferir só as primeiras linhas deixava passar erro no fim do resultado"""
    pytest.importorskip('torch')
    import importlib.util, os
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_medir_cuda_amostra', caminho); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    i = mod._linhas(8192)
    assert i[0] == 0 and i[-1] == 8191 and any(3000 < x < 5000 for x in i) and len(i) == mod.AMOSTRAS
    A = mod.torch.ones(64, 8); B = mod.torch.ones(8, 8); C = A @ B; C[63, 0] = 99                  # um erro na última linha
    assert mod._conf_mm_fp16(C, A, B)[0] is False


# ---------------- tabela da NVIDIA e o peso da memória ----------------
def test_a_tabela_da_nvidia_pascal_e_blackwell_de_datacenter():
    from hw_ai_probe.inventory.backends import cuda
    pascal = cuda.capacidade(None, atributos=lambda: {0: {16: 20, 13: 1700000, 36: 5000000, 37: 256, 75: 6, 76: 1}})[0]
    assert pascal['declared_fp16_tops'] == pytest.approx(20 * 1.7e9 * 4 / 1e12, abs=0.05)       # fp16 nativo da 6.1: 1/64 do fp32
    b200 = cuda.capacidade(None, atributos=lambda: {0: {16: 148, 13: 1965000, 36: 4000000, 37: 8192, 75: 10, 76: 0}})[0]
    assert b200['declared_fp16_tops'] and b200['declared_int8_tops'] == pytest.approx(2 * b200['declared_fp16_tops'], rel=0.01)


def test_a_memoria_soma_um_ponto_a_cada_vez_que_dobra():
    """o limite de 32 GB fazia 128 GB valer o mesmo que 32. Agora a
    memória cresce devagar: até a referência, linear; acima, 1 ponto a cada vez que dobra (8 GB = 1, 16 = 2, 32 = 3, 64 = 4, 128 = 5)"""
    assert [ai.eixo_memoria(gb * 1024) for gb in (4, 8, 16, 32, 64, 128)] == [0.5, 1, 2, 3, 4, 5]
    base = {'int8_tops': 10.0, 'fp16_tops': 10.0, 'memory_bandwidth_gb_s': 100.0}
    pontos = [ai.score_chip({**base, 'memory_mb': gb * 1024}) for gb in (32, 64, 128)]
    assert pontos == sorted(pontos) and len(set(pontos)) == 3                           # mais memória sempre soma
    assert ai.score_chip({**base, 'memory_mb': 128 * 1024}) < 2 * ai.score_chip({**base, 'memory_mb': 8192})   # mas não domina


def test_run_benchmark_ai_file_sem_caminho_da_erro_e_cria_a_pasta(monkeypatch, capsys, tmp_path):
    """'--file' sem caminho era ignorado em silêncio; a pasta que falta não era criada (o scan devices cria)"""
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(ai, 'capacidades_dos_plugins', lambda ctx=None: [])
    monkeypatch.setattr(ai, 'medidores_dos_plugins', lambda: {})
    con = main.console(levantar=_inv)
    assert con.rodar(['run', 'benchmark', 'ai', 'cpu.0', '--file']) == 2
    alvo = tmp_path / 'nova' / 'pasta' / 'ai.json'
    assert con.rodar(['run', 'benchmark', 'ai', 'cpu.0', '--file', str(alvo)]) == 0 and alvo.exists()


def test_o_readme_diz_a_escala_da_memoria_do_codigo():
    import os
    texto = open(os.path.join(os.path.dirname(__file__), '..', '..', 'README.md'), encoding='utf-8').read()
    assert '8 GB = 1, 16 GB = 2, 32 GB = 3, 64 GB = 4, 128 GB = 5' in texto


def test_a_maquina_tem_os_tops_somados_medidos_e_declarados():
    """a saída diz o total (a soma dos chips, o que roda em paralelo)"""
    linhas = [{'device': 'cpu.0', 'score': 600, 'int8_tops': 2.0, 'fp16_tops': 0.5, 'declared_int8_tops': 3.0, 'declared_fp16_tops': 1.5},
              {'device': 'gpu.0', 'score': 1800, 'int8_tops': 24.0, 'fp16_tops': 24.5, 'declared_int8_tops': 98.8, 'declared_fp16_tops': 49.4},
              {'device': 'npu.0', 'score': None, 'int8_tops': None, 'fp16_tops': None, 'declared_int8_tops': 11.5, 'declared_fp16_tops': None}]
    m = ai.score_maquina(linhas)
    assert (m['total_int8_tops'], m['total_fp16_tops']) == (26.0, 25.0)
    assert (m['declared_total_int8_tops'], m['declared_total_fp16_tops']) == (113.3, 50.9)


# ---------------- a banda em vários tamanhos, acima do cache ----------------
def test_os_tamanhos_da_banda_ficam_acima_do_cache():
    """dependendo da placa, 512 MB pode ser muito ou pouco, ou haver algum cache: vários tamanhos, todos com pelo menos o
    dobro do maior cache, e vale o melhor caso"""
    assert ai.tamanhos_banda(24) == [64, 128, 256, 512]                     # um notebook: 24 MB de L3
    assert ai.tamanhos_banda(96) == [256, 512]                              # cache grande: os pequenos caem
    assert ai.tamanhos_banda(768) == [2048]                                 # servidor com cache gigante: um tamanho que passa dele
    assert ai.tamanhos_banda(None) == [64, 128, 256, 512]                   # sem saber o cache: todos


def test_o_plugin_passa_os_tamanhos_ao_script():
    from hw_ai_probe.inventory.backends import openvino
    vistos = []
    ctx = type('C', (), {'python_de': lambda self, *a, **k: 'py', 'importar': lambda self, n: None, 'cache_mb': lambda self: 24,
                         'roda': lambda self, cmd, t: vistos.append(cmd) or '{"problem": "x"}'})()
    openvino.medir_ia(ctx, 'GPU.0', 1)
    assert vistos[0][-1] == '64,128,256,512'


def test_cada_tamanho_da_banda_aparece_nos_testes():
    t = [{'test': 'matrix x vector 64 MB', 'precision': 'fp16', 'runs_as': 'fp16', 'throughput_tops': None, 'bandwidth_gb_s': 44.0,
          'latency_ms': None, 'error_pct': 0.3, 'checked': True}]
    r = ai.medir(_inv(), None, ['gpu.1'], medidores={'openvino': lambda c, a, s: _m(6.0, 3.0, 44.0, t) if a == 'GPU.0' else None},
                 declarada_de=lambda inv: [])
    assert r['tests'][0]['bandwidth_gb_s'] == 44.0 and contract.validar(r, 'run benchmark ai') == []


def test_a_vazao_da_cuda_e_a_mediana_de_tres_janelas(monkeypatch):
    """três janelas no mesmo tempo, vale a mediana — um pico ou uma queda passageira não decide o número"""
    pytest.importorskip('torch')
    import importlib.util, os
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_medir_cuda_jan', caminho); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.torch.cuda.synchronize = lambda: None
    relogio = iter([0, 0, 1, 1, 2, 2, 3, 3] + list(range(4, 100)))                   # cada janela dura 1 'segundo'
    monkeypatch.setattr(mod.time, 'perf_counter', lambda: next(relogio))
    janelas = []
    taxa = mod._vazao(lambda: janelas.append(1), 3.0, janelas_=3)
    assert mod.JANELAS == 3 and taxa > 0
    assert mod._mediana([9.0, 1.0, 5.0]) == 5.0 and mod._mediana([2.0]) == 2.0


def test_a_cpu_hibrida_conta_o_nucleo_eficiente_pela_metade():
    """o declarado multiplicava os 16 núcleos pela taxa do núcleo de desempenho; o eficiente tem metade da largura vetorial"""
    d = common.dispositivo('cpu', id='cpu.0', instructions=['avx2', 'fma', 'avx_vnni'],
                          raw={'core_count': 16, 'performance_core_count': 6, 'efficient_core_count': 10, 'base_clock_mhz': 3000})
    c = ai.cpu_declarada(d)
    assert c['declared_int8_tops'] == pytest.approx((6 + 10 * ai.FATOR_NUCLEO_EFICIENTE) * 3e9 * 128 / 1e12, abs=0.01)


def test_a_conferencia_da_atencao_pega_o_resultado_errado():
    """o formato novo (atenção) na CUDA é conferido contra a CPU como os outros: o certo passa, o corrompido reprova"""
    torch = pytest.importorskip('torch')
    import importlib.util, os
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location('_medir_cuda_att', caminho); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 4, 16, 8, generator=g) for _ in range(3))
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert mod._conf_atencao(y, q, k, v)[0] is True
    y[-1, 0, 0, 0] += 10                                                              # um erro na última sequência
    assert mod._conf_atencao(y, q, k, v)[0] is False


# ---------------- a expectativa de tokens/s de um LLM ----------------
def test_a_expectativa_de_tokens_por_segundo_pela_banda():
    """gerar cada token lê todos os pesos uma vez:
    tokens/s ≈ banda ÷ tamanho dos pesos em int4 (meio byte por parâmetro + 10%); o que não cabe na memória do chip fica null"""
    e = ai.tokens_llm(247.0, 8188)
    assert e['llm_7b_int4_tok_s'] == pytest.approx(247.0 / (7 * 0.5 * 1.1), abs=0.1)
    assert e['llm_14b_int4_tok_s'] is None and e['llm_32b_int4_tok_s'] is None   # 8 GB: 14B (7,7 GB) sem a folga de 1 GB não cabe
    assert ai.tokens_llm(73.0, 32213)['llm_70b_int4_tok_s'] is None                     # 38,5 GB não cabem em 32 GB
    assert ai.tokens_llm(73.0, 65536)['llm_70b_int4_tok_s'] == pytest.approx(73.0 / 38.5, abs=0.05)
    assert set(ai.tokens_llm(None, 8188).values()) == {None}


def test_o_chip_usa_a_melhor_banda_conferida_para_a_expectativa():
    """a banda da matriz × vetor ou a dos pesos int4, a maior que conferiu (o melhor caso, como no resto)"""
    t = [{'test': 'int4 LLM decode 16384x8192 (64 MB of weights)', 'precision': 'int4', 'runs_as': 'int4', 'throughput_tops': 0.26,
          'bandwidth_gb_s': 66.0, 'latency_ms': None, 'error_pct': 0.1, 'checked': True}]
    r = ai.medir(_inv(), None, ['gpu.1'], medidores={'openvino': lambda c, a, s: _m(6.0, 3.0, 47.0, t) if a == 'GPU.0' else None},
                 declarada_de=lambda inv: [])
    g = r['devices'][0]
    assert g['llm_7b_int4_tok_s'] == pytest.approx(66.0 / 3.85, abs=0.1) and contract.validar(r, 'run benchmark ai') == []


def test_a_banda_da_placa_nao_sai_do_cache_da_cpu():
    """o plugin da CUDA escolhia os tamanhos pelo cache da CPU (uma CPU com L3 enorme forçaria matrizes enormes na
    placa); a placa filtra pelo L2 dela, então recebe a lista inteira"""
    from hw_ai_probe.inventory.backends import cuda
    chamadas = []
    ctx = types.SimpleNamespace(python_de=lambda *a, **k: 'py', cache_mb=lambda: 600.0,
                                roda=lambda args, t: chamadas.append(args) or '{"tests": []}')
    cuda.medir_ia(ctx, 0, 1)
    assert chamadas[0][-1] == ','.join(str(t) for t in ai.TAMANHOS_BANDA_MB)


def _modulo_cuda(nome):
    import importlib.util, os
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_cuda.py')
    spec = importlib.util.spec_from_file_location(nome, caminho); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_o_int8_da_cuda_usa_a_matriz_b_em_ordem_de_coluna():
    """com B em ordem de linha, o int8 da placa media um caminho lento da biblioteca de matrizes: numa RTX de notebook, 21–24 TOPS
    contra 79–82 com B em ordem de coluna, o layout que o int8 por Tensor Core espera (o resultado é o mesmo, exato)"""
    torch = pytest.importorskip('torch')
    mod = _modulo_cuda('_medir_cuda_layout')
    A, B = mod._mm_int8(torch.Generator().manual_seed(0), 'cpu', 8, 16, 4)
    assert A.is_contiguous() and B.stride() == (1, 16)                     # B (k × n) guardado por colunas


def test_o_fp16_da_cuda_mede_tambem_a_acumulacao_em_fp16():
    """acumular em fp16 é o modo que o declarado das placas de consumo supõe; com acumulação em fp32 a vazão cai à metade. A medida
    tenta os dois modos (cada um conferido) e o chip fica com o melhor; o modo volta ao padrão depois"""
    torch = pytest.importorskip('torch')
    mod = _modulo_cuda('_medir_cuda_acumula')
    if not hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'): pytest.skip('PyTorch sem o modo de acumulação em fp16')
    nomes = [n for n, _, _ in mod.MODOS_FP16]
    assert len(nomes) == 2 and any('fp16 accumulate' in n for n in nomes)
    with mod._modo_fp16(True): assert torch.backends.cuda.matmul.allow_fp16_accumulation is True
    assert torch.backends.cuda.matmul.allow_fp16_accumulation is False


def test_o_modelo_so_cabe_com_folga_para_contexto_e_runtime():
    """um modelo de 14B em int4 (7,7 GB) 'cabia' numa placa de 8 GB com ~70 MB de sobra, o que na prática dá falta de memória:
    a conta guarda 1 GB para o contexto, as ativações e o runtime"""
    assert ai.FOLGA_MEMORIA_MB == 1024
    assert ai.tokens_llm(247.0, 8188)['llm_14b_int4_tok_s'] is None
    assert ai.tokens_llm(247.0, 8188)['llm_7b_int4_tok_s'] is not None
    assert ai.tokens_llm(100.0, 7885 + 1024)['llm_14b_int4_tok_s'] is not None            # 7,7 GB = 7.884,8 MB


def test_a_soma_da_maquina_conta_cada_dominio_de_memoria_uma_vez():
    """CPU, GPU integrada e NPU dividem a mesma RAM e o mesmo barramento: somar os três conta a memória três vezes. A soma vai por
    domínio de memória: cada placa dedicada à parte, e do domínio da RAM só o melhor chip"""
    linhas = [{'device': 'cpu.0', 'score': 650}, {'device': 'gpu.1', 'score': 790}, {'device': 'npu.0', 'score': 710},
              {'device': 'gpu.0', 'score': 2400}]
    dominios = {'cpu.0': 'ram', 'gpu.1': 'ram', 'npu.0': 'ram', 'gpu.0': 'gpu.0'}
    assert ai.score_maquina(linhas, dominios)['total_score'] == 2400 + 790
    inv = {'devices': [{'id': 'cpu.0', 'type': 'cpu'}, {'id': 'gpu.0', 'type': 'gpu', 'shared_memory': False, 'memory_mb': 8188},
                       {'id': 'gpu.1', 'type': 'gpu', 'shared_memory': True}, {'id': 'npu.0', 'type': 'npu'}]}
    assert ai.dominios_de_memoria(inv) == dominios


def test_o_dominio_de_memoria_usa_o_mesmo_criterio_da_memoria_do_chip():
    """uma GPU integrada que não diz a própria memória usa a RAM no eixo de memória; ela tem de cair no domínio da RAM também, ou a
    RAM entra duas vezes na soma da máquina"""
    inv = {'devices': [{'id': 'cpu.0', 'type': 'cpu'}, {'id': 'gpu.0', 'type': 'gpu', 'shared_memory': None, 'memory_mb': None},
                       {'id': 'gpu.1', 'type': 'gpu', 'shared_memory': None, 'memory_mb': 8192}]}
    assert ai.dominios_de_memoria(inv) == {'cpu.0': 'ram', 'gpu.0': 'ram', 'gpu.1': 'gpu.1'}


def test_o_fp16_do_chip_e_o_da_acumulacao_em_fp32():
    """os frameworks acumulam em fp32 por padrão: o fp16 do chip (e o score) é esse modo, comparável entre placas e ferramentas; o
    modo que acumula em fp16 (mais rápido nas placas de consumo) aparece nos testes, fora do número do chip"""
    torch = pytest.importorskip('torch')
    mod = _modulo_cuda('_medir_cuda_politica')
    assert [conta for _, _, conta in mod.MODOS_FP16] == [True, False]
    out, melhor, notas = {'tests': []}, {'fp16': None, 'int8': None}, []
    mod._teste('m (fp16 accumulate)', 'fp16', out, melhor, notas, lambda: (1, 2), lambda a, b: 0, 1, lambda c, a, b: (True, 0.0, 'ok'),
               0.01, conta_no_chip=False)
    assert melhor['fp16'] is None and out['tests'][0]['checked'] is True


# ---------------- o índice do dispositivo chega inteiro a cada etapa ----------------
def _script_de_medida(monkeypatch, nome, falsos):
    """carrega um script de medida com os runtimes falsos (sem placa e sem o runtime instalado)"""
    import importlib.util, os, sys, types
    for mod_nome, attrs in falsos.items():
        monkeypatch.setitem(sys.modules, mod_nome, types.SimpleNamespace(**attrs) if isinstance(attrs, dict) else attrs)
    caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', nome)
    spec = importlib.util.spec_from_file_location(nome[:-3] + '_indice', caminho); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_os_scripts_de_medida_passam_o_mesmo_dispositivo_a_cada_etapa(monkeypatch):
    """uma reatribuição no main já trocou o índice da placa por uma lista, e a medida inteira da CUDA se perdia no fim: cada etapa
    recebe o dispositivo que entrou"""
    import types
    ns = types.SimpleNamespace
    torch = {'device': lambda s: s, 'Generator': lambda: ns(manual_seed=lambda s: None), 'uint8': None,
             'empty': lambda *a, **k: ns(pin_memory=lambda: 'h'), 'empty_like': lambda *a, **k: 'x',
             'cuda': ns(init=lambda: None, synchronize=lambda: None, empty_cache=lambda: None), 'nn': ns(functional=ns())}
    cuda = _script_de_medida(monkeypatch, '_measure_cuda.py', {'torch': torch, 'torch.nn': torch['nn'], 'torch.nn.functional': ns()})
    vistos = []
    monkeypatch.setattr(cuda, '_usada_mb', lambda i: vistos.append(('usada', i)) or 0)
    monkeypatch.setattr(cuda, '_computacao', lambda d, g, s, out: vistos.append(('computacao', d)))
    monkeypatch.setattr(cuda, '_banda', lambda d, g, s, t, out, i: vistos.append(('banda', d, i)))
    monkeypatch.setattr(cuda, '_vazao', lambda f, s: 1.0)
    cuda.main(1, 0.01)
    assert vistos == [('usada', 1), ('computacao', 'cuda:1'), ('banda', 'cuda:1', 1), ('usada', 1)]
    ov = _script_de_medida(monkeypatch, '_measure_openvino.py', {'openvino': {'Core': lambda: 'core', 'opset13': ns()}, 'openvino.opset13': {}})
    vistos.clear()
    for etapa in ('_computacao', '_int4', '_banda'):
        monkeypatch.setattr(ov, etapa, lambda core, dev, *a, _e=etapa: vistos.append((_e, dev)))
    ov.main('GPU.1', 0.01)
    assert vistos == [('_computacao', 'GPU.1'), ('_int4', 'GPU.1'), ('_banda', 'GPU.1')]
