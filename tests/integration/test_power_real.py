"""The power profile and the temperatures on the real machine: only the format is checked (the values vary per machine). The power
plan API exists only on Windows, so its test runs on the Windows runner of the CI."""
import math, os, re

import pytest

from hw_ai_probe import inventory, power, usage


@pytest.mark.skipif(os.name != 'nt', reason='the power plan API exists only on Windows')
def test_the_active_power_plan_is_read_on_windows():
    guid = power.windows_scheme()
    assert guid and re.fullmatch(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', guid)
    name, where = power.profile()
    assert where == 'power_plan' and name in (*power.WINDOWS_PLANS.values(), 'custom')


def test_the_profile_is_a_name_and_where_it_came_from_or_unknown():
    p = power.profile()
    assert p is None or (isinstance(p[0], str) and p[0] and p[1] in ('power_plan', 'platform_profile', 'energy_performance_preference',
                                                                       'cpufreq_governor'))


def test_the_temperatures_now_are_finite_numbers_of_known_devices():
    inv = inventory.collect(); ids = {d['id'] for d in inv['devices']} | {'cpu.0'}
    for x in usage.temperatures(inventory=inv):
        assert set(x) == {'device', 'temperature_c'} and x['device'] in ids
        assert isinstance(x['temperature_c'], (int, float)) and math.isfinite(x['temperature_c']) and -40 < x['temperature_c'] < 150
