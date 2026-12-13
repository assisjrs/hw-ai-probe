"""The cpuid machine code runs in a page that is never writable and executable at the same time (W^X)."""


def test_the_cpuid_page_is_never_writable_and_executable_at_once():
    """the page must not be RWX (PAGE_EXECUTE_READWRITE); W^X (write as RW, switch to read and execute only before running)
    avoids antivirus alarms and corporate policies"""
    import inspect
    from hw_ai_probe.inventory import instructions
    source = inspect.getsource(instructions._execute_code)
    assert '0x40' not in source and 'VirtualProtect' in source and '0x20' in source   # PAGE_EXECUTE_READ
