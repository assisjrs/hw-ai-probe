"""The conftest used to swap DXGI, DXCore, the registry and memory for doubles here too, and the 'integration' tests ran
the inventory against fake sources. In this folder the sources are the real ones."""
from hw_ai_probe.inventory import common, dxcore, dxgi


def test_integration_uses_the_real_sources():
    from hw_ai_probe.inventory import instructions
    for f, module in ((dxgi.list_all, 'hw_ai_probe.inventory.dxgi'), (dxcore.list_all, 'hw_ai_probe.inventory.dxcore'),
                      (instructions.cpuid, 'hw_ai_probe.inventory.instructions'), (common._default_cache, 'hw_ai_probe.inventory.common'),
                      (common._default_classes, 'hw_ai_probe.inventory.common'),
                      (common._default_registry, 'hw_ai_probe.inventory.common'), (common._default_memory, 'hw_ai_probe.inventory.common')):
        assert f.__module__ == module, f'{f} is a test double here'


def test_real_cores_and_dxcore_only_check_the_shape():
    """what coverage showed as untested (0% and 30%): the real physical core count and the real DXCore list (Windows)"""
    import os, pytest
    if os.name != 'nt': pytest.skip('GetLogicalProcessorInformation and DXCore are Windows-only')
    from hw_ai_probe.inventory import windows
    n = windows.physical_cores()
    assert isinstance(n, int) and 0 < n <= (os.cpu_count() or n)
    adapters = dxcore.list_all()
    assert isinstance(adapters, list) and all({'luid', 'name', 'hardware'} <= set(a) for a in adapters)


def test_real_cache_only_checks_the_shape():
    """the largest processor cache (L3), from the system: an integer in MB, or None"""
    c = common._default_cache()
    assert c is None or (isinstance(c, (int, float)) and 0 < c < 4096)


def test_real_cores_by_efficiency_class():
    import os, pytest
    if os.name != 'nt': pytest.skip('GetLogicalProcessorInformationEx is Windows-only')
    from hw_ai_probe.inventory import windows
    classes = windows.cores_by_efficiency()
    assert classes and sum(classes.values()) == windows.physical_cores() and all(isinstance(k, int) for k in classes)
