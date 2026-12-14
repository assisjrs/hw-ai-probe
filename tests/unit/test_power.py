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


# ---------------- the power profile: the plan the clocks follow ----------------
def _write(root, rel, text):
    path = os.path.join(root, *rel.split('/')); os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write(text + '\n')


def test_on_linux_the_power_profile_comes_from_the_firmware_then_the_cpu_preference_then_the_governor(tmp_path):
    """on a laptop the power plan moves the clocks more than the system does, and the result did not say which one was on: the
    firmware profile (platform_profile) wins; else the CPU energy preference; else the cpufreq governor; with none, unknown"""
    r = str(tmp_path)
    assert power.linux_profile(r) is None
    _write(r, 'sys/devices/system/cpu/cpu0/cpufreq/scaling_governor', 'powersave')
    assert power.linux_profile(r) == ('powersave', 'cpufreq_governor')
    _write(r, 'sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference', 'balance_performance')
    assert power.linux_profile(r) == ('balance_performance', 'energy_performance_preference')
    _write(r, 'sys/firmware/acpi/platform_profile', 'low-power')
    assert power.linux_profile(r) == ('low-power', 'platform_profile')


def test_on_windows_the_power_plan_has_its_english_name_and_a_custom_one_says_custom():
    """the plan names are translated by Windows ('Equilibrado'): the known plans come out by their id, in English"""
    assert power.from_windows_scheme('381B4222-F694-41F0-9685-FF5BB260DF2E') == ('balanced', 'power_plan')
    assert power.from_windows_scheme('8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c') == ('high_performance', 'power_plan')
    assert power.from_windows_scheme('a1841308-3541-4fab-bc81-f71556f20b4a') == ('power_saver', 'power_plan')
    assert power.from_windows_scheme('e9a42b02-d5df-448d-aa00-03f14749eb61') == ('ultimate_performance', 'power_plan')
    assert power.from_windows_scheme('12345678-0000-0000-0000-000000000000') == ('custom', 'power_plan')
    assert power.from_windows_scheme(None) is None


def test_the_ai_measurement_reports_the_power_profile():
    from test_ai import _inventory, _m
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: _m(6.0, 3.0, 47.0, [])}, declared_from=lambda inv: [],
                 power_source_fn=lambda: 'ac', power_profile_fn=lambda: ('performance', 'energy_performance_preference'))
    assert r['power_profile'] == 'performance' and r['power_profile_source'] == 'energy_performance_preference'
    r = ai.measure(_inventory(), None, ['gpu.1'], meters={'openvino': lambda c, a, s: _m(6.0, 3.0, 47.0, [])}, declared_from=lambda inv: [],
                 power_profile_fn=lambda: None)
    assert r['power_profile'] is None and r['power_profile_source'] is None
    assert contract.validate(r, 'run benchmark ai') == []


def test_the_profile_asks_the_system_of_each_platform(monkeypatch):
    monkeypatch.setattr(power, 'windows_scheme', lambda: '8C5E7FDA-E8BF-4A96-9A85-A6E23A8C635C')
    monkeypatch.setattr(power, 'linux_profile', lambda root='/': ('powersave', 'cpufreq_governor'))
    assert power.profile(system='nt') == ('high_performance', 'power_plan')
    assert power.profile(system='posix') == ('powersave', 'cpufreq_governor')
