"""The power source of the measurement: on a laptop running on battery the measurements drop 30–60%, so whoever compares results needs to know whether the
machine was plugged in. FAKE data here (the real system is left to the integration tests)."""
import os

from hw_ai_probe import contract, power, ai


def _source(root, name, kind, online):
    folder = os.path.join(root, 'sys', 'class', 'power_supply', name); os.makedirs(folder)
    open(os.path.join(folder, 'type'), 'w').write(kind + '\n')
    if online is not None: open(os.path.join(folder, 'online'), 'w').write(f'{online}\n')


def test_on_windows_the_power_line_says_ac_or_battery():
    assert power.from_windows_status(1) == 'ac' and power.from_windows_status(0) == 'battery'
    assert power.from_windows_status(255) is None                          # 255: the system does not know


def test_on_linux_the_mains_source_says_ac_or_battery(tmp_path):
    r = str(tmp_path) + '/'
    assert power.linux(r) is None                                         # no sources (a desktop without the folder): unknown
    _source(str(tmp_path), 'BAT0', 'Battery', None); _source(str(tmp_path), 'AC', 'Mains', 0)
    assert power.linux(r) == 'battery'
    open(os.path.join(str(tmp_path), 'sys', 'class', 'power_supply', 'AC', 'online'), 'w').write('1\n')
    assert power.linux(r) == 'ac'


def test_the_ai_measurement_reports_the_power_source():
    from test_ai import _inventory, _m
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: _m(6.0, 3.0, 47.0, [])}, declared_from=lambda inv: [],
                 power_source_fn=lambda: 'battery')
    assert r['power_source'] == 'battery' and contract.validate(r, 'run benchmark ai') == []


def test_on_linux_a_usb_c_charger_is_also_ac(tmp_path):
    """a laptop charged over USB-C PD has a source of type USB, not Mains: with it online the machine is plugged in"""
    r = str(tmp_path) + '/'
    _source(str(tmp_path), 'BAT0', 'Battery', None); _source(str(tmp_path), 'ucsi-source-psy-USBC000-001', 'USB', 1)
    assert power.linux(r) == 'ac'


def _scope(root, name, scope):
    open(os.path.join(root, 'sys', 'class', 'power_supply', name, 'scope'), 'w').write(scope + '\n')


def test_on_linux_extra_usb_types_count_as_an_external_source(tmp_path):
    r = str(tmp_path) + '/'
    _source(str(tmp_path), 'BAT0', 'Battery', None)
    for i, kind in enumerate(('USB_DCP', 'USB_CDP', 'USB_ACA', 'USB_PD_PPS')):
        _source(str(tmp_path), f'U{i}', kind, 1 if kind == 'USB_PD_PPS' else 0)
    assert power.linux(r) == 'ac'                                         # an online USB_PD_PPS counts: the type is an external source
    open(os.path.join(str(tmp_path), 'sys', 'class', 'power_supply', 'U3', 'online'), 'w').write('0\n')
    assert power.linux(r) == 'battery'


def test_on_linux_peripheral_entries_with_device_scope_are_ignored(tmp_path):
    """mouse, dock and controller show up in power_supply with scope 'Device'; their battery and plug say nothing about the machine"""
    r = str(tmp_path) + '/'
    _source(str(tmp_path), 'BAT0', 'Battery', None); _source(str(tmp_path), 'AC', 'Mains', 0)
    _source(str(tmp_path), 'dock', 'USB', 1); _scope(str(tmp_path), 'dock', 'Device')
    assert power.linux(r) == 'battery'                                    # the online source of the dock does not make the machine "plugged in"


def test_on_linux_without_a_system_battery_the_machine_is_on_ac(tmp_path):
    """a desktop runs on mains power even if the Mains source reads 'offline'; only a peripheral battery (Device) does not count"""
    r = str(tmp_path) + '/'
    _source(str(tmp_path), 'AC', 'Mains', 0)
    assert power.linux(r) == 'ac'
    _source(str(tmp_path), 'mouse', 'Battery', None); _scope(str(tmp_path), 'mouse', 'Device')
    assert power.linux(r) == 'ac'                                         # the mouse battery is not the system one
    _source(str(tmp_path), 'BAT0', 'Battery', None)
    assert power.linux(r) == 'battery'
