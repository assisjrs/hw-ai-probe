"""The measuring scripts run in the Python of each runtime and cannot share a module with the library: what must match between them
is checked here, on their text."""
import pathlib, re

SCRIPTS = sorted((pathlib.Path(__file__).resolve().parents[2] / 'hw_ai_probe' / 'inventory' / 'backends').glob('_measure_*.py'))


def test_every_runtime_rounds_the_compute_tops_the_same_way():
    """CUDA rounded the TOPS to one decimal and OpenVINO to two: an attention test of 0.03 TOPS came out as 0.0 TOPS, checked. Each
    script that measures compute rounds its TOPS with TOPS_DECIMALS, and the value is the same in all of them (Vulkan measures the
    bandwidth only, ADR-0024)"""
    from hw_ai_probe.inventory import backends
    bandwidth_only = backends.bandwidth_only()                            # the plugins whose MEASURES has no compute
    compute = [p for p in SCRIPTS if p.stem[len('_measure_'):] not in bandwidth_only]
    assert len(compute) >= 2
    values = {}
    for path in compute:
        text = path.read_text(encoding='utf-8')
        found = re.search(r'^TOPS_DECIMALS = (\d+)', text, re.M)
        assert found, f'{path.name}: no TOPS_DECIMALS'
        values[path.name] = int(found.group(1))
        assert re.search(r'^def _tops\(', text, re.M), f'{path.name}: no _tops'      # 0.0034 TOPS is not 0.0 (two significant digits)
        assert not re.findall(r'tops = round\(', text), f'{path.name}: the compute TOPS go through _tops'
        assert re.findall(r'tops = _tops\(', text), f'{path.name}: no tops = _tops(...)'
    assert len(set(values.values())) == 1, values


def test_every_runtime_stops_in_time_the_same_way():
    """a slow chip ran past the plugin timeout and the whole measure was lost (ADR-0020): every script has the time limit and the
    rule of the slow run, and takes the limit as its fifth argument (from sys.argv or the argv it is given)"""
    for path in SCRIPTS:
        text = path.read_text(encoding='utf-8')
        for piece in (r'^DEADLINE = None', r'^SLOW_RUN_FACTOR = 5\b', r'^def _out_of_time\(', r'^def _slow\(', r'^def main\(.*budget_s=None\b', r'\bargv\[4\]'):
            assert re.search(piece, text, re.M), f'{path.name}: {piece}'


def test_every_plugin_job_has_its_script_in_the_package():
    from hw_ai_probe.inventory import backends
    jobs = [(name, script) for name, mod in backends.discover() for script in getattr(mod, 'JOBS', {}).values()]
    assert jobs and all((SCRIPTS[0].parent / script).is_file() for _, script in jobs), jobs


def test_the_image_effects_are_the_same_in_every_runtime():
    """a different blur in one runtime would compare two different jobs: the numbers and the names of the effects match (ADR-0028)"""
    scripts = sorted(SCRIPTS[0].parent.glob('_image_*.py')); found = []
    for path in scripts:
        text = path.read_text(encoding='utf-8')
        found.append(([re.search(rf'^{line}.*$', text, re.M).group(0).split('#')[0] for line in ('HEIGHT, WIDTH', 'BLUR, SHARPEN, GLOW', 'SHARPEN_AMOUNT', 'TINT', 'TOLERANCE')],
                      re.findall(r"\('([a-z() ]+)', ", text[text.index('EFFECTS = '):].split('\n\n')[0])))
    assert len(scripts) >= 2 and all(f == found[0] for f in found) and len(found[0][1]) == 5, found
    from hw_ai_probe import image
    assert image.CHAIN in found[0][1]
