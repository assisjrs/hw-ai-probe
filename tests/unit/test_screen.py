"""The state of the screen in every benchmark: a Windows in modern standby (screen off, programs still running) measures lower, and two runs of the
same code looked like a change of the code. Here the sources are fake; what is not known stays null, never a guess."""
import json

import pytest

from hw_ai_probe import __main__ as main, benchmarks, chips, contract, custom, screen


def _connector(root, name, status='connected', enabled='enabled', dpms='On'):
    d = root / 'sys' / 'class' / 'drm' / name; d.mkdir(parents=True)
    for file, value in (('status', status), ('enabled', enabled), ('dpms', dpms)):
        if value is not None: (d / file).write_text(value + '\n')


def test_windows_says_off_on_or_dimmed_and_a_dimmed_screen_is_on():
    assert [screen.from_windows_display(x) for x in (0, 1, 2, 7, None)] == ['off', 'on', 'on', None, None]


@pytest.mark.parametrize('connectors, expected', [
    ([dict(name='card0-eDP-1')], 'on'),
    ([dict(name='card0-eDP-1', dpms='Off')], 'off'),
    ([dict(name='card0-eDP-1', enabled='disabled')], 'off'),                                     # connected, but nothing drives it
    ([dict(name='card0-eDP-1', dpms='Off'), dict(name='card1-HDMI-A-1')], 'on'),                 # the lid closed, an external screen on
    ([dict(name='card0-HDMI-A-1', status='disconnected', enabled='disabled', dpms='Off')], 'none'),   # a server
    ([dict(name='card0-eDP-1', dpms=None)], None),
    ([dict(name='card0-VGA-1', status='unknown')], None),
    ([dict(name='card0-DP-1', status='disconnected'), dict(name='card0-Writeback-1', status='unknown')], 'none'),   # not a screen
    ([], None)])                                                                                  # a container: nothing to read
def test_on_linux_the_connectors_of_the_kernel_say_it(tmp_path, connectors, expected):
    for c in connectors: _connector(tmp_path, **c)
    assert screen.linux(str(tmp_path)) == expected


def test_a_card_that_shows_no_connector_may_have_a_screen_the_kernel_does_not_list(tmp_path):
    """the NVIDIA driver without modeset registers the card and no connector: 'none' would be a guess"""
    _connector(tmp_path, 'card0-DP-1', status='disconnected'); (tmp_path / 'sys' / 'class' / 'drm' / 'card1').mkdir()
    assert screen.linux(str(tmp_path)) is None


def test_the_state_counts_the_start_and_the_end():
    assert screen.over('on', 'on') == 'on' and screen.over('off', 'off') == 'off' and screen.over('none', 'none') == 'none'
    assert screen.over('on', 'off') == 'changed' == screen.over('off', 'on')
    assert screen.over('on', None) is None and screen.over(None, 'off') is None and screen.over(None, None) is None


def _states(monkeypatch, *states):
    left = list(states); monkeypatch.setattr(screen, 'state', lambda: left.pop(0)); return left


def test_every_benchmark_reads_the_screen_before_and_after(monkeypatch, tmp_path):
    from hw_ai_probe import ai
    expected = tmp_path / 'e.txt'; expected.write_text('x'); inv = {'devices': []}
    empty = lambda name: lambda: chips.run(name, inv, None, {}, temperatures_fn=lambda: [], power_source_fn=lambda: None, power_profile_fn=lambda: None)
    import sys
    for name, call in (('memory', lambda: benchmarks.memory(size_mb=1, target_time_s=0)), ('disk', lambda: benchmarks.disk(str(tmp_path), size_mb=1)),
                       ('ai', lambda: ai.measure(inv, meters={}, declared_from=lambda i: [], measure_hints={})),
                       ('custom', lambda: custom.measure(inv, [sys.executable, '-c', "print('x')"], str(expected))),
                       *((n, empty(n)) for n in ('concurrency', 'image', 'video', 'vram'))):
        left = _states(monkeypatch, 'on', 'off'); r = call()
        assert (r['benchmark'], r['screen_state'], left) == (name, 'changed', [])
        assert contract.validate(r, f'run benchmark {name}') == [], name


@pytest.mark.parametrize('state, warned', [('off', True), ('changed', True), ('on', False), ('none', False), (None, False)])
def test_a_measurement_with_the_screen_off_warns_and_keeps_the_json(monkeypatch, capsys, state, warned):
    import io
    monkeypatch.setattr(benchmarks, 'memory', lambda **kw: {'benchmark': 'memory', 'screen_state': state})
    out = io.StringIO(); assert main.console().run(['run', 'benchmark', 'memory', '-o', 'json'], output=out) == 0
    err = capsys.readouterr().err
    assert ('warning: screen:' in err) is warned and json.loads(out.getvalue())['screen_state'] == state


def test_custom_warns_too(monkeypatch, capsys, tmp_path):
    import io
    expected = tmp_path / 'e.txt'; expected.write_text('x')
    monkeypatch.setattr(custom, 'measure', lambda *a, **kw: {'benchmark': 'custom', 'screen_state': 'off'})
    assert main.console(collect=lambda: {'devices': []}).run(['run', 'benchmark', 'custom', '--expected', str(expected), '-o', 'json', '--', 'python'], output=io.StringIO()) == 0
    assert 'warning: screen:' in capsys.readouterr().err
