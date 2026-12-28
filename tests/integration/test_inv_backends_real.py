"""the tests of test_inv_backends.py that read the real machine (the result varies by machine; only the format and the check)."""
import types

from hw_ai_probe.inventory import backends, common
from hw_ai_probe.inventory.backends import cuda, directml, metal, openvino, rocm, vulkan

SMI = '0, Fake Discrete 8G, 8188, 555.10, 8.9\n'


def test_real_dxgi_only_checks_the_format():
    import os, pytest
    if os.name != 'nt': pytest.skip('DXGI is Windows-only')
    from hw_ai_probe.inventory import dxgi
    import importlib; real = importlib.reload(dxgi).list_all()                 # conftest replaces list_all; here, the real one
    assert all(set(a) == {'index', 'name', 'vendor_id', 'device_id', 'dedicated_mb', 'shared_mb', 'software', 'luid', 'pci_slot'} for a in real)
    assert [a['index'] for a in real] == list(range(len(real)))
