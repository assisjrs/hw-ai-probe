"""The measurements in their own file: measurements.json, in English, per task and per generic device (gpu.0…).
The library only keeps what was measured; what is decided (preferences, locks, limits) stays with whoever decides. No state: the path comes
from the caller."""
import json

from hw_ai_probe import measurements as m


def test_a_missing_file_is_an_empty_set(tmp_path):
    assert m.load(str(tmp_path / 'missing.json')) == {'schema': m.SCHEMA_ID, 'updated_at': None, 'tasks': {}}


def test_register_write_and_read_back(tmp_path):
    path = str(tmp_path / 'measurements.json'); d = m.load(path)
    m.register(d, 'task-a', 'gpu.0', {'value': 47.4, 'unit': 'x realtime', 'quality': 'transcript 100% equal to the CPU one',
                                         'checked': True, 'measured_at': '2026-11-30 18:54', 'source': 'b_voz.json'})
    m.register(d, 'task-a', 'cpu.0', {'value': 4.4, 'unit': 'x realtime', 'checked': True})
    m.write(path, d, now='2026-12-10 16:00')
    loaded = m.load(path)
    assert loaded['schema'] == m.SCHEMA_ID and loaded['updated_at'] == '2026-12-10 16:00'
    assert loaded['tasks']['task-a']['gpu.0']['value'] == 47.4 and loaded['tasks']['task-a']['cpu.0'] == {'value': 4.4, 'unit': 'x realtime', 'checked': True}
    assert list(loaded['tasks']['task-a']) == ['cpu.0', 'gpu.0']                    # stable order: by type and number


def test_unknown_field_in_the_measurement_is_refused(tmp_path):
    import pytest
    d = m.load(str(tmp_path / 'x.json'))
    with pytest.raises(ValueError, match='time'): m.register(d, 't', 'cpu.0', {'time': 1})


def test_write_is_atomic_and_in_english(tmp_path):
    path = tmp_path / 'measurements.json'; d = m.load(str(path))
    m.register(d, 'vad', 'npu.0', {'value': 1.1, 'unit': 's', 'checked': False, 'quality': 'marks 18% speech where there is 94%'})
    m.write(str(path), d, now='2026-12-10 16:00')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['measurements.json']   # no leftover temporary file
    assert set(json.loads(path.read_text(encoding='utf-8'))) == {'schema', 'updated_at', 'tasks'}


def test_dates_in_utc_with_seconds_the_same_in_the_measurements_and_in_the_run_log():
    """every date the library writes is ISO 8601 UTC with seconds (YYYY-mm-ddTHH:MM:SSZ). The measurements had minutes only
    while the run log had seconds: two formats for the same kind of field (_at)"""
    import re
    from hw_ai_probe import measurements, sentinel
    assert re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', measurements.now())
    assert measurements.now(0) == sentinel._iso(0) == '1970-01-01T00:00:00Z'
    assert measurements.from_local('2026-12-10 09:10', tz_offset_s=-3 * 3600) == '2026-12-10T12:10:00Z'   # the migration of the stored dates


def test_a_measurements_file_written_with_minutes_stays_valid(tmp_path):
    """the files written before the seconds have dates such as 2026-12-10T16:00Z: they still load and still pass the contract,
    with no migration (a stricter time pattern would reject every stored file)"""
    from hw_ai_probe import contract, measurements
    old = {'schema': measurements.SCHEMA_ID, 'updated_at': '2026-12-10T16:00Z',
           'tasks': {'task_a': {'gpu.0': {'value': 47.4, 'unit': 'x realtime', 'quality': 'ok', 'checked': True,
                                          'measured_at': '2026-12-10T15:58Z', 'source': 'bench'}}}}
    path = tmp_path / 'measurements.json'; path.write_text(json.dumps(old), encoding='utf-8')
    d = measurements.load(str(path))
    assert d['updated_at'] == '2026-12-10T16:00Z' and contract.validate(d, 'measurements file') == []
    assert contract.validate(d['tasks']['task_a']['gpu.0'], 'measure') == []


def test_from_local_tolerates_date_only_and_unknown_format():
    """capabilities.json has date-only values ('2026-12-03'); an unknown format stays as it is (it does not abort)"""
    from hw_ai_probe import measurements
    assert measurements.from_local('2026-12-03', tz_offset_s=-3 * 3600) == '2026-12-03T03:00:00Z'
    assert measurements.from_local('garbage', tz_offset_s=-3 * 3600) == 'garbage'
