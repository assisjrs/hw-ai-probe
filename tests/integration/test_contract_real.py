"""the tests of test_contract.py that read the real machine (the result varies per machine; only the format and the verification)."""
import hashlib, json, os, sys

import pytest

from hw_ai_probe import benchmarks, contract, inventory, sentinel, usage

# the fingerprint of each contract version: changed a field without bumping the version (and migrating the stored files)? it breaks here


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='the officially supported systems are Windows and Linux (ADR-0019)')
def test_the_real_outputs_of_this_machine(tmp_path):
    assert contract.validate(inventory.collect(), 'inventory') == []
    assert contract.validate(usage.read(), 'get usage') == []
    assert contract.validate(benchmarks.memory(size_mb=16), 'run benchmark memory') == []
    assert contract.validate(benchmarks.disk(str(tmp_path), size_mb=8), 'run benchmark disk') == []
    from hw_ai_probe import ai
    from hw_ai_probe.inventory import common
    assert contract.validate(ai.declared(inventory.collect(), ctx=common.Ctx()), 'get capability') == []   # fast: nothing runs on the chips
