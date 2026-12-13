"""O validador do contrato (hw_ai_probe.contrato): pega campo a mais, a menos, de tipo errado, número inválido, hora impossível e
nome fora da regra; e um coletor que já deixou o raw fora do padrão."""
import pytest

from hw_ai_probe import contrato, inventario


@pytest.mark.parametrize('estraga, acha', [
    (lambda d: d.update(extra=1), 'unknown field'),
    (lambda d: d.pop('name'), 'missing field'),
    (lambda d: d.update(memory_mb='8'), 'expected int'),
    (lambda d: d.update(identified=None), 'null'),
    (lambda d: d['raw'].update(PNPDeviceID='x'), 'naming rule'),
    (lambda d: d['backends'].append({'name': 'x', 'indice': 0}), 'unknown field'),
])
def test_o_validador_pega_o_defeito(estraga, acha):
    from hw_ai_probe.inventario import comum
    d = comum.dispositivo('gpu', id='gpu.0', name='Fake'); d['backends'] = [{'name': 'cuda', 'index': 0}]
    assert contrato.validar(d, 'device') == []
    estraga(d)
    assert any(acha in e for e in contrato.validar(d, 'device'))


def test_o_tipo_de_medida_sem_unidade_quebra_a_regra():
    assert any('unit' in e for e in contrato.erros_de_nome({'outputs': {'x': {'speed': 'num'}}, 'types': {}, 'units': ['_mb']}))


def test_a_hora_termina_em_at_e_e_iso_utc():
    assert any('_at' in e for e in contrato.erros_de_nome({'outputs': {'x': {'ts': 'time'}}, 'types': {}, 'units': []}))
    assert contrato._erros('2026-12-12 10:00', 'time', 'x', contrato.carregar()) and not contrato._erros('2026-12-12T10:00:00Z', 'time', 'x', contrato.carregar())


def test_a_npu_do_cim_tem_o_raw_no_padrao():
    from test_inv_levantar import ctx_falso
    npu = next(d for d in inventario.levantar(ctx_falso())['devices'] if d['type'] == 'npu')
    assert set(npu['raw']) == {'name', 'manufacturer', 'pnp_class', 'pnp_device_id'}


@pytest.mark.parametrize('valor, spec', [(float('nan'), 'num'), (-1, 'count'), ('9999-99-99T99:99Z', 'time'), (float('inf'), 'num?')])
def test_o_validador_recusa_numero_invalido_e_hora_impossivel(valor, spec):
    assert contrato._erros(valor, spec, 'x', contrato.carregar())


def test_tipo_nomeado_com_interrogacao_aceita_null():
    assert contrato._erros(None, 'warning?', 'x', contrato.carregar()) == []
