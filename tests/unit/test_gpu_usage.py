"""A GPU agora e a árvore de processos. Leitura pura:
sem cache nem arquivo (quem compartilha a leitura entre processos é o programa que usa a lib)."""
import os, types
import pytest


@pytest.fixture
def nvidia_smi(monkeypatch):
    """nvidia-smi falso: as saídas das duas consultas (processos e memória da placa); conta as chamadas"""
    estado = types.SimpleNamespace(apps='', gpu='', chamadas=0, erro=None)
    def falso(cmd, **kw):
        estado.chamadas += 1
        if estado.erro: raise estado.erro
        return types.SimpleNamespace(stdout=estado.apps if 'compute-apps' in cmd[1] else estado.gpu, returncode=0)
    monkeypatch.setattr('subprocess.run', falso)
    return estado


def test_traduz_o_nvidia_smi(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.apps = '1234, 512, C:\\\\x\\\\python.exe\n999, [N/A], app.exe\n'; nvidia_smi.gpu = '2048, 8188, 35\n'
    assert gpu_usage.ler_agora() == {'processes': [{'pid': 1234, 'memory_used_mb': 512, 'name': 'python.exe'}, {'pid': 999, 'memory_used_mb': None, 'name': 'app.exe'}],
                                   'memory_used_mb': 2048, 'memory_mb': 8188, 'utilization_pct': 35}     # o % de uso


def test_sem_nvidia_smi_a_gpu_e_vazia(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.erro = FileNotFoundError('nvidia-smi')
    assert gpu_usage.ler_agora() == {'processes': [], 'memory_used_mb': 0, 'memory_mb': 0, 'utilization_pct': 0}


def test_numero_do_nvidia_smi_ou_none_no_wddm():
    from hw_ai_probe.inventory.backends import cuda
    assert cuda._num('12.7') == 12 and cuda._num('[N/A]') is None


def test_a_leitura_nao_guarda_nada(nvidia_smi):
    from hw_ai_probe import gpu_usage
    nvidia_smi.gpu = '300, 8188, 5\n'
    assert gpu_usage.ler_agora()['memory_used_mb'] == 300 and gpu_usage.ler_agora()['memory_used_mb'] == 300 and nvidia_smi.chamadas == 4


def test_pais_tem_este_processo_e_o_pai_dele():
    from hw_ai_probe import processes
    assert processes.pais()[os.getpid()] == os.getppid()
