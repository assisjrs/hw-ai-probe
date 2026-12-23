"""What a job of run benchmark concurrency keeps in use: counted by what the process really holds, not by the size of the numbers."""
import platform

import pytest

from hw_ai_probe.inventory.backends import _own_memory


def test_it_adds_until_the_memory_asked_for_is_really_held():
    """a runtime that keeps each matrix three times: counting 16 MB for each would hold three times what was asked"""
    held = [0]; grows = iter([136, 80, 25, 80, 25, 80, 25, 80, 25, 80])
    def add(): held[0] += next(grows)
    assert _own_memory.fill(500, add, lambda count: held[0]) == 8 and 500 <= held[0] < 500 + 136


def test_without_a_reading_the_declared_size_counts():
    added = []
    assert _own_memory.fill(100, lambda: added.append(1), lambda count: count * 16) == 7 and len(added) == 7


def test_no_memory_asked_for_is_one_piece():
    added = []
    assert _own_memory.fill(0, lambda: added.append(1), lambda count: 0) == 1 and len(added) == 1


@pytest.mark.skipif(platform.system() not in ('Linux', 'Windows'), reason='the process memory is read on Linux and Windows')
def test_the_memory_of_this_process_is_read_and_follows_what_it_holds():
    before = _own_memory.mb(); block = bytearray(64 * 2 ** 20); block[::4096] = b'x' * len(block[::4096]); after = _own_memory.mb()
    assert before > 1 and 48 <= after - before <= 96, (before, after)
