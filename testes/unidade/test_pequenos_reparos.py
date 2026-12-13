"""Reparos pequenos de robustez: /proc que não existe (macOS), arquivos abertos com `with` e utf-8, e a consulta do OpenVINO sem exec."""
import ast
import os
import types

from hw_ai_probe import energia, processos
from hw_ai_probe.inventario.backends import openvino

RAIZ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'hw_ai_probe')


def test_pais_sem_proc_devolve_vazio_em_vez_de_quebrar(monkeypatch):
    """onde não há /proc (macOS) o os.listdir levanta FileNotFoundError; o defeito era a exceção subir até o chamador"""
    def sem_proc(_):
        raise FileNotFoundError('/proc')
    monkeypatch.setattr(processos, 'os', types.SimpleNamespace(name='posix', listdir=sem_proc))
    assert processos.pais() == {}


def test_energia_abre_arquivos_com_with_e_utf8():
    """todo open() de energia.py está num `with` e diz o encoding: não deixa o arquivo aberto nem depende do locale"""
    arv = ast.parse(open(os.path.join(RAIZ, 'energia.py'), encoding='utf-8').read())
    em_with = {id(i.context_expr) for n in ast.walk(arv) if isinstance(n, ast.With) for i in n.items}
    aberturas = [n for n in ast.walk(arv) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'open']
    assert aberturas, 'a guarda ficou cega: energia.py não abre mais arquivos?'
    assert all(id(n) in em_with and any(k.arg == 'encoding' for k in n.keywords) for n in aberturas)


def test_energia_linux_le_a_fonte_pelo_with(tmp_path):
    pasta = tmp_path / 'sys' / 'class' / 'power_supply' / 'AC'; pasta.mkdir(parents=True)
    (pasta / 'type').write_text('Mains\n', encoding='utf-8'); (pasta / 'online').write_text('1\n', encoding='utf-8')
    assert energia.linux(str(tmp_path) + '/') == 'ac'


def test_o_openvino_le_os_gops_sem_exec():
    """o exec lia o DEVICE_GOPS no processo atual; agora é uma função comum, a mesma que o outro Python roda como script"""
    assert 'exec(' not in open(os.path.join(RAIZ, 'inventario', 'backends', 'openvino.py'), encoding='utf-8').read()

    class Chave:
        def __init__(self, nome): self.nome = nome
        def get_type_name(self): return self.nome

    class Core:
        available_devices = ['GPU.0', 'NPU']
        def get_property(self, d, n):
            if d == 'NPU': raise RuntimeError('sem DEVICE_GOPS')
            return {Chave('f16'): 9216.0, Chave('i8'): 18432.0}
    modulo = types.SimpleNamespace(Core=Core)
    ctx = types.SimpleNamespace(importar=lambda nome: modulo)
    r = openvino.capacidade(ctx)
    assert [x['device'] for x in r] == ['GPU.0'] and r[0]['declared_int8_tops'] == 18.4 and r[0]['declared_fp16_tops'] == 9.2


def test_o_script_do_outro_python_e_a_mesma_funcao():
    """DRY: o texto que roda noutro Python vem do código da função, não de uma cópia escrita à mão"""
    assert 'def gops_dos_dispositivos' in openvino.CONSULTA_GOPS and 'print(json.dumps(' in openvino.CONSULTA_GOPS
