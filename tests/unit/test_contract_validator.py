"""The contract validator (hw_ai_probe.contract): catches an extra field, a missing one, a wrong type, an invalid number, an impossible
time and a name that breaks the rule; and a collector that once left raw out of the standard."""
import pytest

from hw_ai_probe import contract, inventory


@pytest.mark.parametrize('spoil, expected_text', [
    (lambda d: d.update(extra=1), 'unknown field'),
    (lambda d: d.pop('name'), 'missing field'),
    (lambda d: d.update(memory_mb='8'), 'expected int'),
    (lambda d: d.update(identified=None), 'null'),
    (lambda d: d['raw'].update(PNPDeviceID='x'), 'naming rule'),
    (lambda d: d['backends'].append({'name': 'x', 'idx': 0}), 'unknown field'),
])
def test_the_validator_catches_the_defect(spoil, expected_text):
    from hw_ai_probe.inventory import common
    d = common.new_device('gpu', id='gpu.0', name='Fake'); d['backends'] = [{'name': 'cuda', 'index': 0}]
    assert contract.validate(d, 'device') == []
    spoil(d)
    assert any(expected_text in e for e in contract.validate(d, 'device'))


def test_a_measure_type_without_a_unit_breaks_the_rule():
    assert any('unit' in e for e in contract.naming_errors({'outputs': {'x': {'speed': 'num'}}, 'types': {}, 'units': ['_mb']}))


def test_time_ends_in_at_and_is_iso_utc():
    assert any('_at' in e for e in contract.naming_errors({'outputs': {'x': {'ts': 'time'}}, 'types': {}, 'units': []}))
    assert contract._errors('2026-12-12 10:00', 'time', 'x', contract.load()) and not contract._errors('2026-12-12T10:00:00Z', 'time', 'x', contract.load())


def test_the_cim_npu_has_raw_in_the_standard():
    from test_inv_collect import fake_ctx
    npu = next(d for d in inventory.collect(fake_ctx())['devices'] if d['type'] == 'npu')
    assert set(npu['raw']) == {'name', 'manufacturer', 'pnp_class', 'pnp_device_id'}


@pytest.mark.parametrize('value, spec', [(float('nan'), 'num'), (-1, 'count'), ('9999-99-99T99:99Z', 'time'), (float('inf'), 'num?')])
def test_the_validator_rejects_an_invalid_number_and_an_impossible_time(value, spec):
    assert contract._errors(value, spec, 'x', contract.load())


def test_a_named_type_with_a_question_mark_accepts_null():
    assert contract._errors(None, 'warning?', 'x', contract.load()) == []
