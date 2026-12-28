"""The PCI address of a Windows video adapter from its LUID (gdi32, D3DKMT). FAKE gdi32 here: the structures are the real ones."""
from hw_ai_probe.inventory import adapter_address

LUID = '0x00000001_0x0000abcd'


class _FakeGdi32:
    """answers the address of the one adapter it has; counts what was opened and not closed"""
    def __init__(self, bus=1, device=0, function=0, opens=0, answers=0): self.address, self.opens, self.answers, self.open = (bus, device, function), opens, answers, []
    def D3DKMTOpenAdapterFromLuid(self, p):
        if self.opens: return self.opens
        assert (p._obj.luid_high, p._obj.luid_low) == (1, 0xabcd)
        p._obj.handle = 77; self.open.append(77); return 0
    def D3DKMTQueryAdapterInfo(self, p):
        assert (p._obj.handle, p._obj.type, p._obj.size) == (77, 6, 12)                 # 6: KMTQAITYPE_ADAPTERADDRESS, three UINT
        out = adapter_address.ctypes.cast(p._obj.data, adapter_address.ctypes.POINTER(adapter_address._Address)).contents
        out.bus, out.device, out.function = self.address
        return self.answers
    def D3DKMTCloseAdapter(self, p): self.open.remove(p._obj.value); return 0


def test_the_address_is_written_like_the_one_of_the_inventory():
    """0000:bb:dd.f in hexadecimal; Windows puts the PCI segment above the 8 bits of the bus"""
    assert adapter_address.pci_slot(LUID, _FakeGdi32(bus=10, device=31, function=7)) == '0000:0a:1f.7'
    assert adapter_address.pci_slot(LUID, _FakeGdi32(bus=0x10a)) == '0001:0a:00.0'


def test_an_address_the_system_does_not_say_is_unknown():
    """an adapter that is gone, a query that fails, an adapter that is not on PCI (all bits set), no LUID and no gdi32: None, not a wrong address"""
    assert adapter_address.pci_slot(LUID, _FakeGdi32(opens=-1)) is None
    assert adapter_address.pci_slot(LUID, _FakeGdi32(answers=-1)) is None
    assert adapter_address.pci_slot(LUID, _FakeGdi32(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)) is None
    assert adapter_address.pci_slot(None, _FakeGdi32()) is None
    assert adapter_address.pci_slot(LUID, object()) is None                             # Windows before 8 has no such function


def test_every_adapter_opened_is_closed():
    """get usage runs in a loop: a handle left open in each reading would add up"""
    for gdi in (_FakeGdi32(), _FakeGdi32(answers=-1)):
        adapter_address.pci_slot(LUID, gdi); assert gdi.open == []
