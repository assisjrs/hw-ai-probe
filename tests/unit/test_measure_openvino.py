"""o script de medida do OpenVINO sem o OpenVINO instalado: o runtime é um dublê, e só as funções que leem o modelo
compilado e as janelas são testadas"""
import importlib.util, os, sys, types
import pytest
from hw_ai_probe import ai


class _V:
    def __init__(self, v): self.v = v
    def astype(self, _): return self.v


class _Op:
    def __init__(self, **info): self.info = {k: _V(v) for k, v in info.items()}
    def get_rt_info(self): return self.info


class _Compilado:
    def __init__(self, ops=None): self.ops = ops
    def get_runtime_model(self):
        if self.ops is None: raise RuntimeError('not supported on this device')
        return types.SimpleNamespace(get_ordered_ops=lambda: self.ops)


@pytest.fixture(scope='module')
def mod():
    falso = types.ModuleType('openvino'); falso.opset13 = types.ModuleType('openvino.opset13')
    antes = {k: sys.modules.get(k) for k in ('openvino', 'openvino.opset13')}
    sys.modules.update({'openvino': falso, 'openvino.opset13': falso.opset13})
    try:
        caminho = os.path.join(os.path.dirname(ai.__file__), 'inventory', 'backends', '_measure_openvino.py')
        spec = importlib.util.spec_from_file_location('_medir_openvino_teste', caminho); m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m); yield m
    finally:
        for k, v in antes.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_a_precisao_de_execucao_vem_da_conta_principal(mod):
    cm = _Compilado([_Op(layerType='Input', runtimePrecision='f32'), _Op(layerType='FullyConnected', runtimePrecision='u8')])
    assert mod._execucao(cm) == 'int8'
    assert mod._execucao(_Compilado(None)) is None                         # a NPU não abre o modelo compilado


def test_os_pesos_int4_so_valem_quando_o_runtime_mostra_que_ficaram_em_int4(mod):
    """o int4 gravava a precisão da conta e seguia conferido mesmo se o runtime desempacotasse os pesos (a banda contaria
    meio byte por peso). Visto na CPU: a constante dos pesos sai 'i4'; na Arc o modelo compilado não mostra as constantes"""
    cpu = _Compilado([_Op(layerType='Const', runtimePrecision='i4'), _Op(layerType='FullyConnected', runtimePrecision='i4')])
    desempacotado = _Compilado([_Op(layerType='Const', runtimePrecision='f16'), _Op(layerType='FullyConnected', runtimePrecision='f16')])
    gpu = _Compilado([_Op(layerType='Reorder', runtimePrecision='f32'), _Op(layerType='FullyConnected', runtimePrecision='f16')])
    assert mod._pesos_int4(cpu) is True
    assert mod._pesos_int4(desempacotado) is False                         # não conta
    assert mod._pesos_int4(gpu) is None and mod._pesos_int4(_Compilado(None)) is None   # não dá para saber: fica a nota


def test_a_mediana_das_janelas(mod):
    assert mod._mediana([3.0, 1.0, 2.0]) == 2.0 and mod.JANELAS == 3


def test_a_soma_da_conferencia_e_feita_um_eixo_por_vez(mod):
    """na NPU, a soma de 65.536 elementos da atenção num passo só dava infinito (a atenção em si conferia, com erro de 0,06%):
    a conferência soma um eixo por vez, do último para o primeiro, e o resultado é o mesmo"""
    chamadas = []
    falso = types.SimpleNamespace(reduce_sum=lambda y, eixo, manter: chamadas.append(list(eixo.v)) or f'soma({y})',
                                  constant=lambda arr: _V(list(arr)))
    assert mod._soma(falso, 'y', [2, 3]) == 'soma(soma(y))' and chamadas == [[3], [2]]
