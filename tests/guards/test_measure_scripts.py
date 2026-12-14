"""The measuring scripts run in the Python of each runtime and cannot share a module with the library: what must match between them
is checked here, on their text."""
import pathlib, re

SCRIPTS = sorted((pathlib.Path(__file__).resolve().parents[2] / 'hw_ai_probe' / 'inventory' / 'backends').glob('_measure_*.py'))


def test_every_runtime_rounds_the_compute_tops_the_same_way():
    """CUDA rounded the TOPS to one decimal and OpenVINO to two: an attention test of 0.03 TOPS came out as 0.0 TOPS, checked. Each
    script rounds its compute TOPS with TOPS_DECIMALS, and the value is the same in all of them"""
    assert len(SCRIPTS) >= 2
    values = {}
    for path in SCRIPTS:
        text = path.read_text(encoding='utf-8')
        found = re.search(r'^TOPS_DECIMALS = (\d+)', text, re.M)
        assert found, f'{path.name}: no TOPS_DECIMALS'
        values[path.name] = int(found.group(1))
        compute = re.findall(r'tops = round\(.*?/ 1e12, (\w+)\)', text)
        assert compute and all(x == 'TOPS_DECIMALS' for x in compute), f'{path.name}: {compute}'
    assert len(set(values.values())) == 1, values
