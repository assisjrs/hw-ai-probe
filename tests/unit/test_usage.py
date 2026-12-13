"""O uso agora de cada acelerador e da RAM (monitoramento ao vivo, não só da NVIDIA, e com comando na CLI). Windows: os
contadores de desempenho das GPUs (os do Gerenciador de Tarefas; cobrem a iGPU e o NPU), casados com o DXGI pelo LUID;
o NPU é o adaptador com motor 'neural'. Dados FALSOS aqui."""
import json, types

from hw_ai_probe import usage

AMOSTRAS = [
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 30.0},
    {'c': 'utilization percentage', 'i': 'pid_11_luid_0x00000000_0x000000a1_phys_0_eng_0_engtype_3d', 'v': 25.0},   # mesmo motor: soma
    {'c': 'utilization percentage', 'i': 'pid_10_luid_0x00000000_0x000000a1_phys_0_eng_5_engtype_copy', 'v': 70.0},
    {'c': 'utilization percentage', 'i': 'pid_12_luid_0x00000000_0x000000b2_phys_0_eng_0_engtype_3d', 'v': 2.0},
    {'c': 'utilization percentage', 'i': 'pid_13_luid_0x00000000_0x000000c3_phys_0_eng_0_engtype_neural', 'v': 40.0},
    {'c': 'utilization percentage', 'i': 'pid_14_luid_0x00000000_0x000000d4_phys_0_eng_0_engtype_3d', 'v': 1.0},     # o adaptador de software
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 2048 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000a1_phys_0', 'v': 100 * 1048576},
    {'c': 'dedicated usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 0},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000b2_phys_0', 'v': 1378 * 1048576},
    {'c': 'shared usage', 'i': 'luid_0x00000000_0x000000c3_phys_0', 'v': 50 * 1048576}]
DXGI = [{'index': 0, 'name': 'Fake iGPU', 'luid': '0x00000000_0x000000b2', 'dedicated_mb': 128, 'shared_mb': 18000, 'software': False},
        {'index': 1, 'name': 'Fake Discrete 8G', 'luid': '0x00000000_0x000000a1', 'dedicated_mb': 7956, 'shared_mb': 18000, 'software': False},
        {'index': 2, 'name': 'Basic Render', 'luid': '0x00000000_0x000000d4', 'dedicated_mb': 0, 'shared_mb': 18000, 'software': True}]


def test_cada_adaptador_com_o_motor_mais_ocupado_e_a_memoria_em_uso():
    a = usage.adaptadores(AMOSTRAS)
    assert a['0x00000000_0x000000a1'] == {'utilization_pct': 70.0, 'memory_used_mb': 2048, 'shared_memory_used_mb': 100, 'neural': False}
    assert a['0x00000000_0x000000c3']['neural'] is True and a['0x00000000_0x000000c3']['utilization_pct'] == 40.0


def test_os_dispositivos_com_o_id_generico_e_o_nome_do_dxgi():
    d = usage.dispositivos(usage.adaptadores(AMOSTRAS), DXGI)
    n = {'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None}                       # os dois campos novos (sem leitura: null)
    assert d == [{'device': 'gpu.0', 'name': 'Fake Discrete 8G', 'utilization_pct': 70.0, 'memory_used_mb': 2048, 'shared_memory_used_mb': 100, 'memory_mb': 7956, **n},
                 {'device': 'gpu.1', 'name': 'Fake iGPU', 'utilization_pct': 2.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 1378, 'memory_mb': None, **n},
                 {'device': 'npu.0', 'name': None, 'utilization_pct': 40.0, 'memory_used_mb': 0, 'shared_memory_used_mb': 50, 'memory_mb': None, **n}]


def test_a_ram_e_a_leitura_inteira(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 32000, 'memory_available_mb': 12000})
    r = usage.ler(contadores=lambda: AMOSTRAS, dxgi=lambda: DXGI, sistema='Windows', leituras=lambda: [])
    assert r[0] == {'device': 'memory', 'name': 'system memory', 'utilization_pct': 62.5, 'memory_used_mb': 20000, 'shared_memory_used_mb': None, 'memory_mb': 32000,
                    'temperature_c': None, 'clock_mhz': None, 'pcie_generation': None, 'pcie_lane_count': None}
    assert [x['device'] for x in r] == ['memory', 'cpu.0', 'gpu.0', 'gpu.1', 'npu.0']


def test_sem_contadores_so_a_ram_e_fora_do_windows_tambem(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1000, 'memory_available_mb': 500})
    r = usage.ler(contadores=lambda: [], dxgi=lambda: DXGI, sistema='Windows', leituras=lambda: [])      # as GPUs aparecem, com o uso desconhecido
    assert [x['device'] for x in r] == ['memory', 'cpu.0', 'gpu.0', 'gpu.1'] and all(x['utilization_pct'] is None for x in r[1:])
    assert [x['device'] for x in usage.ler(dxgi=lambda: [], sistema='Linux', inventory=lambda: {'devices': []}, leituras=lambda: [],
                                         cpu=lambda: {})] == ['memory', 'cpu.0']


def test_get_usage_no_console(capsys, monkeypatch):
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(usage, 'ler', lambda **kw: [{'device': 'memory', 'name': 'system memory', 'utilization_pct': 50.0, 'memory_used_mb': 1,
                                                    'shared_memory_used_mb': None, 'memory_mb': 2}])
    cod = main.console(levantar=lambda: {}).rodar(['get', 'usage', '-o', 'json']); out = capsys.readouterr().out
    assert cod == 0 and json.loads(out)[0]['device'] == 'memory'


# ---------------- fora do Windows, a GPU pelos plugins (o objetivo é responder tudo de forma agnóstica) ----------------
def test_fora_do_windows_cada_gpu_e_npu_do_inventario_com_o_uso_dos_plugins(monkeypatch):
    from hw_ai_probe.inventory import common
    inv = {'devices': [common.dispositivo('cpu', name='c'),
                       dict(common.dispositivo('gpu', name='Fake Discrete 8G', backends=[{'name': 'cuda', 'index': 0}]), id='gpu.0'),
                       dict(common.dispositivo('gpu', name='Fake Graphics'), id='gpu.1'),
                       dict(common.dispositivo('npu', name='Fake NPU'), id='npu.0')]}
    leituras = [{'backend': 'cuda', 'index': 0, 'utilization_pct': 35.0, 'memory_used_mb': 2048, 'memory_mb': 8188}]
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 32000, 'memory_available_mb': 16000})
    linhas = {x['device']: x for x in usage.ler(sistema='Linux', inventory=lambda: inv, leituras=lambda: leituras, cpu=lambda: {})}
    assert set(linhas) == {'memory', 'cpu.0', 'gpu.0', 'gpu.1', 'npu.0'}
    assert (linhas['gpu.0']['utilization_pct'], linhas['gpu.0']['memory_used_mb'], linhas['gpu.0']['memory_mb']) == (35.0, 2048, 8188)
    assert linhas['gpu.0']['name'] == 'Fake Discrete 8G'
    assert linhas['gpu.1']['utilization_pct'] is None and linhas['npu.0']['memory_used_mb'] is None      # existe, mas o uso é desconhecido


def test_o_plugin_cuda_le_todas_as_placas(monkeypatch):
    from hw_ai_probe.inventory.backends import cuda
    import types
    monkeypatch.setattr('subprocess.run', lambda cmd, **kw: types.SimpleNamespace(
        stdout='0, Fake A, 35, 2048, 8188, 53, 2010\n1, Fake B, 0, 10, 24576, [N/A], [N/A]\n', returncode=0))
    assert cuda.uso_dispositivos() == [
        {'backend': 'cuda', 'index': 0, 'name': 'Fake A', 'utilization_pct': 35.0, 'memory_used_mb': 2048, 'memory_mb': 8188, 'temperature_c': 53, 'clock_mhz': 2010},
        {'backend': 'cuda', 'index': 1, 'name': 'Fake B', 'utilization_pct': 0.0, 'memory_used_mb': 10, 'memory_mb': 24576, 'temperature_c': None, 'clock_mhz': None}]


# ---------------- temperatura e clock ao vivo; a CPU no get usage ----------------
CPU_WIN = [{'c': 'processor frequency', 'i': '_total', 'v': 1154.0}, {'c': '% processor performance', 'i': '_total', 'v': 173.9},
           {'c': '% processor utility', 'i': '_total', 'v': 6.0}, {'c': 'temperature', 'i': '\\_tz.tz00', 'v': 318.15},
           {'c': 'temperature', 'i': '\\_tz.tz01', 'v': 330.15}]


def test_windows_a_cpu_com_uso_clock_e_temperatura_dos_contadores(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 32000, 'memory_available_mb': 12000})
    r = {x['device']: x for x in usage.ler(contadores=lambda: AMOSTRAS + CPU_WIN, dxgi=lambda: DXGI, sistema='Windows', leituras=lambda: [])}
    cpu = r['cpu.0']
    assert (cpu['utilization_pct'], cpu['clock_mhz'], cpu['temperature_c']) == (6.0, 2007, 57.0)      # 1154 × 173,9%; a zona mais quente
    assert r['gpu.0']['clock_mhz'] is None


def test_windows_sem_zona_termica_a_temperatura_e_desconhecida(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    r = {x['device']: x for x in usage.ler(contadores=lambda: CPU_WIN[:3], dxgi=lambda: [], sistema='Windows', leituras=lambda: [])}
    assert r['cpu.0']['temperature_c'] is None and r['cpu.0']['clock_mhz'] == 2007


def test_a_gpu_ganha_temperatura_e_clock_do_plugin_pelo_nome(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    leituras = [{'backend': 'cuda', 'index': 0, 'name': 'Fake Discrete 8G', 'utilization_pct': 70.0, 'memory_used_mb': 2048, 'memory_mb': 8188,
                 'temperature_c': 53, 'clock_mhz': 2010}]
    r = {x['device']: x for x in usage.ler(contadores=lambda: AMOSTRAS, dxgi=lambda: DXGI, sistema='Windows', leituras=lambda: leituras)}
    assert (r['gpu.0']['temperature_c'], r['gpu.0']['clock_mhz']) == (53, 2010) and r['gpu.1']['temperature_c'] is None


def test_linux_a_cpu_pelo_proc_cpufreq_e_hwmon(tmp_path):
    (tmp_path / 'proc').mkdir()
    for n, khz in ((0, 2000000), (1, 3000000)):
        d = tmp_path / 'sys' / 'devices' / 'system' / 'cpu' / f'cpu{n}' / 'cpufreq'; d.mkdir(parents=True)
        (d / 'scaling_cur_freq').write_text(f'{khz}\n')
    h = tmp_path / 'sys' / 'class' / 'hwmon' / 'hwmon3'; h.mkdir(parents=True)
    (h / 'name').write_text('coretemp\n'); (h / 'temp1_input').write_text('52000\n'); (h / 'temp2_input').write_text('61000\n')
    o = tmp_path / 'sys' / 'class' / 'hwmon' / 'hwmon4'; o.mkdir(parents=True)
    (o / 'name').write_text('nvme\n'); (o / 'temp1_input').write_text('70000\n')                       # não é a CPU
    stats = iter(['cpu  100 0 100 800 0 0 0 0 0 0\n', 'cpu  150 0 150 900 0 0 0 0 0 0\n'])
    c = usage.cpu_linux(str(tmp_path), lambda: next(stats))
    assert c == {'utilization_pct': 50.0, 'clock_mhz': 2500, 'temperature_c': 61.0}


def test_get_usage_mostra_temperatura_e_clock(capsys, monkeypatch):
    from hw_ai_probe import __main__ as main, commands  # noqa: F401
    monkeypatch.setattr(usage, 'ler', lambda **kw: [{'device': 'gpu.0', 'name': 'g', 'utilization_pct': 1.0, 'memory_used_mb': 1, 'shared_memory_used_mb': 0,
                                                    'memory_mb': 8, 'temperature_c': 53, 'clock_mhz': 2010}])
    main.console().rodar(['get', 'usage']); out = capsys.readouterr().out
    assert 'TEMPERATURE_C' in out and 'CLOCK_MHZ' in out and '2010' in out
    main.console().rodar(['explain', 'usage', '-o', 'json']); assert 'temperature_c' in capsys.readouterr().out


# ---------------- bordas da leitura ----------------
class _PdhFalso:
    """o buffer muda entre medir e ler (as instâncias do GPU Engine são por processo): a 1ª leitura devolve PDH_MORE_DATA"""
    def __init__(self): self.leituras = 0
    def PdhGetFormattedCounterArrayW(self, h, fmt, tam, n, buf):
        if buf is None: tam._obj.value = 64 * (self.leituras + 1); return usage.PDH_MORE_DATA
        self.leituras += 1
        if self.leituras == 1: return usage.PDH_MORE_DATA
        n._obj.value = 0; return 0


def test_pdh_repete_a_leitura_quando_as_instancias_mudam():
    pdh = _PdhFalso()
    assert usage._array_pdh(pdh, None) is not None and pdh.leituras == 2


def test_duas_placas_iguais_cada_uma_com_a_sua_leitura(monkeypatch):
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    dxgi = [{'index': 0, 'name': 'Fake Twin', 'luid': '0x0_0xa1', 'dedicated_mb': 8000, 'shared_mb': 1, 'software': False},
            {'index': 1, 'name': 'Fake Twin', 'luid': '0x0_0xa2', 'dedicated_mb': 8000, 'shared_mb': 1, 'software': False}]
    leituras = [{'backend': 'cuda', 'index': i, 'name': 'Fake Twin', 'temperature_c': t, 'clock_mhz': 1000} for i, t in ((0, 50), (1, 70))]
    r = [x for x in usage.ler(contadores=lambda: [], dxgi=lambda: dxgi, sistema='Windows', leituras=lambda: leituras) if x['device'].startswith('gpu')]
    assert sorted(x['temperature_c'] for x in r) == [50, 70]


def test_fora_do_windows_o_inventario_e_levantado_uma_vez_por_processo(monkeypatch):
    """o get usage é ao vivo: chamado em laço (um monitor), não refaz o inventário inteiro (plugins, nvidia-smi) a cada leitura"""
    from hw_ai_probe import inventory
    vezes = []
    monkeypatch.setattr(inventory, 'levantar', lambda: vezes.append(1) or {'devices': []})
    usage._inventario_do_processo.cache_clear()
    for _ in range(3): usage.ler(sistema='Linux', leituras=lambda: [], cpu=lambda: {})
    usage._inventario_do_processo.cache_clear()
    assert len(vezes) == 1


def test_linux_o_tempo_de_maquina_virtual_nao_conta_duas_vezes():
    """guest e guest_nice já estão dentro de user e nice no /proc/stat; somar as 10 colunas contava duas vezes"""
    stats = iter(['cpu  100 0 100 800 0 0 0 0 50 0\n', 'cpu  150 0 150 900 0 0 0 0 100 0\n'])
    assert usage.cpu_linux('/nao/existe', lambda: next(stats))['utilization_pct'] == 50.0


def test_sem_contadores_o_get_usage_avisa(monkeypatch, capsys):
    """num sandbox que bloqueia os contadores, o uso das GPUs e da CPU saía null sem aviso; agora o
    get usage avisa na saída de erro, como o get devices (o JSON não muda)"""
    monkeypatch.setattr(usage, '_memoria', lambda: {'memory_mb': 1, 'memory_available_mb': 1})
    avisos = []
    usage.ler(contadores=lambda: [], dxgi=lambda: [], sistema='Windows', leituras=lambda: [], pcie=lambda: {}, avisar=avisos.append)
    assert [a['source'] for a in avisos] == ['pdh'] and avisos[0]['hint']
    from hw_ai_probe import __main__ as main
    monkeypatch.setattr(usage, 'ler', lambda avisar=None, **kw: (avisar({'source': 'pdh', 'problem': 'no data', 'hint': 'h'}) if avisar else None) or [])
    main.console().rodar(['get', 'usage', '-o', 'json'])
    o = capsys.readouterr()
    assert 'warning: pdh: no data' in o.err and o.out.strip() == '[]'
