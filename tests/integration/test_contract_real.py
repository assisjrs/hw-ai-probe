"""the tests of test_contract.py that read the real machine (the result varies per machine; only the format and the verification)."""
import hashlib, json, os

from hw_ai_probe import benchmarks, contract, inventory, sentinel, usage

# the fingerprint of each contract version: changed a field without bumping the version (and migrating the stored files)? it breaks here


def test_the_real_outputs_of_this_machine(tmp_path):
    """what this machine really answers follows the contract, on every system the suite runs on: a system without official
    support (ADR-0019) shows here how far its output is from it"""
    assert contract.validate(inventory.collect(), 'inventory') == []
    assert contract.validate(usage.read(), 'get usage') == []
    assert contract.validate(benchmarks.memory(size_mb=16), 'run benchmark memory') == []
    assert contract.validate(benchmarks.disk(str(tmp_path), size_mb=8), 'run benchmark disk') == []
    from hw_ai_probe import ai
    from hw_ai_probe.inventory import common
    assert contract.validate(ai.declared(inventory.collect(), ctx=common.Ctx()), 'get capability') == []   # fast: nothing runs on the chips
