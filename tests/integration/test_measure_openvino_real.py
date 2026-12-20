"""the OpenVINO measuring script on the real machine, without OpenVINO: what it reads from the operating system"""
import sys
import pytest
from test_measure_openvino import mod                                    # noqa: F401 — the script with OpenVINO as a double


def test_the_process_ram_follows_a_real_allocation(mod):
    """the int4 test compares the RAM the compiled model takes with the size of the weights (INT4_RAM_FACTOR): a reading that
    does not move (0, a wrong structure for the system call) would let unpacked weights count. 64 MB written must show up"""
    np = pytest.importorskip('numpy')
    if sys.platform not in ('win32', 'linux'):                            # no reading here (macOS): unknown, the int4 rule as before
        assert mod._rss_mb() is None; return
    before = mod._rss_mb()
    assert isinstance(before, int) and before > 0, before
    block = np.ones(64 * 2 ** 20, dtype=np.uint8)                        # written: the pages are really in RAM
    grown = mod._rss_mb() - before
    del block
    assert 48 <= grown <= 128, f'{grown} MB after writing 64 MB'
