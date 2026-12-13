"""As medidas em arquivo próprio: measurements.json, em inglês, por tarefa e por dispositivo genérico (gpu.0…).
A lib só guarda o que foi medido; o que se decide (preferências, travas, limites) fica com quem decide. Sem estado: o caminho vem
de quem chama."""
import json

from hw_ai_probe import measurements as m


def test_arquivo_que_nao_existe_e_um_conjunto_vazio(tmp_path):
    assert m.carregar(str(tmp_path / 'nada.json')) == {'schema': m.ESQUEMA, 'updated_at': None, 'tasks': {}}


def test_registrar_gravar_e_ler_de_volta(tmp_path):
    arq = str(tmp_path / 'measurements.json'); d = m.carregar(arq)
    m.registrar(d, 'task-a', 'gpu.0', {'value': 47.4, 'unit': 'x realtime', 'quality': 'transcript 100% equal to the CPU one',
                                         'checked': True, 'measured_at': '2026-11-30 18:54', 'source': 'b_voz.json'})
    m.registrar(d, 'task-a', 'cpu.0', {'value': 4.4, 'unit': 'x realtime', 'checked': True})
    m.gravar(arq, d, agora='2026-12-10 16:00')
    lido = m.carregar(arq)
    assert lido['schema'] == m.ESQUEMA and lido['updated_at'] == '2026-12-10 16:00'
    assert lido['tasks']['task-a']['gpu.0']['value'] == 47.4 and lido['tasks']['task-a']['cpu.0'] == {'value': 4.4, 'unit': 'x realtime', 'checked': True}
    assert list(lido['tasks']['task-a']) == ['cpu.0', 'gpu.0']                    # ordem estável: por tipo e número


def test_campo_desconhecido_na_medida_e_recusado(tmp_path):
    import pytest
    d = m.carregar(str(tmp_path / 'x.json'))
    with pytest.raises(ValueError, match='tempo'): m.registrar(d, 't', 'cpu.0', {'tempo': 1})


def test_gravar_e_atomico_e_em_ingles(tmp_path):
    arq = tmp_path / 'measurements.json'; d = m.carregar(str(arq))
    m.registrar(d, 'vad', 'npu.0', {'value': 1.1, 'unit': 's', 'checked': False, 'quality': 'marks 18% speech where there is 94%'})
    m.gravar(str(arq), d, agora='2026-12-10 16:00')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['measurements.json']   # sem sobra de arquivo temporário
    assert set(json.loads(arq.read_text(encoding='utf-8'))) == {'schema', 'updated_at', 'tasks'}


def test_datas_no_formato_utc_com_z():
    """toda data no formato YYYY-mm-ddTHH:MMZ (UTC)"""
    import re
    from hw_ai_probe import measurements
    assert re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z', measurements.agora())
    assert measurements.agora(0) == '1970-01-01T00:00Z'
    assert measurements.de_local('2026-12-10 09:10', fuso_s=-3 * 3600) == '2026-12-10T12:10Z'      # a migração das datas gravadas


def test_de_local_tolera_data_so_do_dia_e_formato_desconhecido():
    """o capacidades.json tem datas só do dia ('2026-12-03'); formato que não se conhece fica como está (não aborta)"""
    from hw_ai_probe import measurements
    assert measurements.de_local('2026-12-03', fuso_s=-3 * 3600) == '2026-12-03T03:00Z'
    assert measurements.de_local('lixo', fuso_s=-3 * 3600) == 'lixo'
