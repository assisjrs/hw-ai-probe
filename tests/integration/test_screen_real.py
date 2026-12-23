"""The state of the screen on the real machine: the value varies, so only what it may be is checked; on Windows the system always answers."""
import os

from hw_ai_probe import screen


def test_the_state_is_one_of_the_known_ones_and_windows_always_answers():
    s = screen.state()
    assert s in ('on', 'off', 'none', None)
    if os.name == 'nt': assert s in ('on', 'off')
